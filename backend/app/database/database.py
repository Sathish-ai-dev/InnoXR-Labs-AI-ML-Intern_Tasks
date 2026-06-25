import datetime
import numpy as np
from typing import List, Optional, Dict
from sqlalchemy import Column, String, Float, DateTime, Integer, ForeignKey, select, text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import declarative_base
from backend.config.config import settings, logger

# We import pgvector. If pgvector package is not installed or available, we fall back to a mock array type
try:
    from pgvector.sqlalchemy import Vector
    HAS_PGVECTOR = True
except ImportError:
    from sqlalchemy.types import UserDefinedType
    class Vector(UserDefinedType):
        def __init__(self, dim):
            self.dim = dim
        def get_col_spec(self, **kw):
            return f"VECTOR({self.dim})"
    HAS_PGVECTOR = False

Base = declarative_base()

class Person(Base):
    __tablename__ = "persons"

    person_id  = Column(String, primary_key=True)
    dress_color = Column(String, nullable=True)
    body_type  = Column(String, nullable=True)
    height     = Column(Float, nullable=True)
    gender     = Column(String, nullable=True)           # NEW: Male | Female | Unknown
    first_seen = Column(DateTime, default=datetime.datetime.utcnow)
    last_seen  = Column(DateTime, default=datetime.datetime.utcnow,
                        onupdate=datetime.datetime.utcnow)

class EmbeddingModel(Base):
    __tablename__ = "embeddings"

    id        = Column(Integer, primary_key=True, autoincrement=True)
    person_id = Column(String, ForeignKey("persons.person_id"), nullable=False)
    embedding = Column(Vector(512), nullable=False)

class TrackingHistory(Base):
    __tablename__ = "tracking_history"

    id        = Column(Integer, primary_key=True, autoincrement=True)
    person_id = Column(String, ForeignKey("persons.person_id"), nullable=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    camera_id = Column(String, nullable=False)

# Async engine setup
engine = create_async_engine(settings.DATABASE_URL, echo=False)
async_session = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

# ── In-memory fallback ────────────────────────────────────────────────────────
class MemoryDB:
    def __init__(self):
        self.persons         = {}   # person_id -> dict
        self.embeddings      = []   # list of {"person_id": str, "embedding": list}
        self.tracking_history = []  # list of dicts

    def clear(self):
        self.persons.clear()
        self.embeddings.clear()
        self.tracking_history.clear()

memory_db   = MemoryDB()
db_connected = False

# ── Initialisation ────────────────────────────────────────────────────────────

async def init_db():
    """Initializes tables and creates pgvector extension if available."""
    global db_connected
    if settings.MOCK_INFERENCE and "sqlite" in settings.DATABASE_URL:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        db_connected = True
        return

    try:
        async with engine.begin() as conn:
            if HAS_PGVECTOR:
                await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
            await conn.run_sync(Base.metadata.create_all)
            # Add gender column if the table already existed without it
            try:
                await conn.execute(
                    text("ALTER TABLE persons ADD COLUMN IF NOT EXISTS gender VARCHAR;")
                )
            except Exception:
                pass  # Column may already exist
        db_connected = True
        logger.info("Database initialized successfully.")
    except Exception as e:
        db_connected = False
        logger.warning(f"Failed to initialize database: {e}. Running with In-Memory fallback.")

# ── Query helpers ─────────────────────────────────────────────────────────────

async def get_similar_person(embedding: list, threshold: float = 0.80) -> Optional[str]:
    """
    Searches for the closest matching person using cosine similarity.
    Cosine distance = 1 - similarity. For similarity > threshold, distance < (1-threshold).
    """
    global db_connected
    max_distance = 1.0 - threshold

    if not db_connected:
        # Memory DB fallback
        best_sim = -1.0
        matched_id = None
        for record in memory_db.embeddings:
            v1 = np.array(embedding)
            v2 = np.array(record["embedding"])
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 > 0 and n2 > 0:
                sim = float(np.dot(v1, v2) / (n1 * n2))
                if sim > best_sim:
                    best_sim = sim
                    matched_id = record["person_id"]
        if best_sim >= threshold:
            logger.info(f"MemoryDB Match: {matched_id} sim={best_sim:.3f}")
            return matched_id
        return None

    try:
        async with async_session() as session:
            vector_str = "[" + ",".join(map(str, embedding)) + "]"
            query = text(
                "SELECT person_id, embedding <=> :emb AS distance "
                "FROM embeddings ORDER BY distance LIMIT 1"
            )
            result = await session.execute(query, {"emb": vector_str})
            row = result.fetchone()
            if row:
                person_id, distance = row[0], row[1]
                similarity = 1.0 - distance
                if similarity >= threshold:
                    logger.info(f"DB Match: {person_id} sim={similarity:.3f}")
                    return person_id
    except Exception as e:
        logger.error(f"Error querying similar person: {e}. Falling back to memory db.")
        db_connected = False
        return await get_similar_person(embedding, threshold)
    return None


async def create_or_update_person(
    person_id: str,
    dress_color: str,
    body_type: str,
    height: float,
    gender: str = "Unknown",
) -> None:
    """Creates a new person record or updates an existing one."""
    now = datetime.datetime.utcnow()

    if not db_connected:
        if person_id not in memory_db.persons:
            memory_db.persons[person_id] = {
                "person_id": person_id,
                "dress_color": dress_color,
                "body_type": body_type,
                "height": height,
                "gender": gender,
                "first_seen": now,
                "last_seen": now,
            }
        else:
            memory_db.persons[person_id].update({
                "dress_color": dress_color,
                "body_type": body_type,
                "height": height,
                "gender": gender,
                "last_seen": now,
            })
        return

    try:
        async with async_session() as session:
            async with session.begin():
                result = await session.execute(
                    select(Person).where(Person.person_id == person_id)
                )
                person = result.scalars().first()
                if not person:
                    person = Person(
                        person_id=person_id,
                        dress_color=dress_color,
                        body_type=body_type,
                        height=height,
                        gender=gender,
                        first_seen=now,
                        last_seen=now,
                    )
                    session.add(person)
                else:
                    person.dress_color = dress_color
                    person.body_type   = body_type
                    person.height      = height
                    person.gender      = gender
                    person.last_seen   = now
    except Exception as e:
        logger.error(f"Error saving person: {e}")


async def save_embedding(person_id: str, embedding: list) -> None:
    """Saves a feature embedding vector for a person."""
    if not db_connected:
        memory_db.embeddings.append({"person_id": person_id, "embedding": embedding})
        return
    try:
        async with async_session() as session:
            async with session.begin():
                session.add(EmbeddingModel(person_id=person_id, embedding=embedding))
    except Exception as e:
        logger.error(f"Error saving embedding: {e}")


async def add_tracking_event(person_id: str, camera_id: str) -> None:
    """Adds a tracking event to history."""
    now = datetime.datetime.utcnow()
    if not db_connected:
        memory_db.tracking_history.append({
            "person_id": person_id,
            "timestamp": now,
            "camera_id": camera_id,
        })
        return
    try:
        async with async_session() as session:
            async with session.begin():
                session.add(TrackingHistory(
                    person_id=person_id,
                    timestamp=now,
                    camera_id=camera_id,
                ))
    except Exception as e:
        logger.error(f"Error adding tracking history: {e}")


async def fetch_person_details(person_id: str) -> Optional[dict]:
    """Fetches details of a specific person."""
    if not db_connected:
        return memory_db.persons.get(person_id)
    try:
        async with async_session() as session:
            result = await session.execute(
                select(Person).where(Person.person_id == person_id)
            )
            person = result.scalars().first()
            if person:
                return {
                    "person_id":  person.person_id,
                    "dress_color": person.dress_color,
                    "body_type":  person.body_type,
                    "height":     person.height,
                    "gender":     person.gender,
                    "first_seen": person.first_seen,
                    "last_seen":  person.last_seen,
                }
    except Exception as e:
        logger.error(f"Error fetching person details: {e}")
    return None


async def list_all_persons() -> List[dict]:
    """Lists all registered persons in the database."""
    if not db_connected:
        return list(memory_db.persons.values())
    try:
        async with async_session() as session:
            result = await session.execute(
                select(Person).order_by(Person.first_seen.desc())
            )
            persons = result.scalars().all()
            return [
                {
                    "person_id":  p.person_id,
                    "dress_color": p.dress_color,
                    "body_type":  p.body_type,
                    "height":     p.height,
                    "gender":     p.gender,
                    "first_seen": p.first_seen,
                    "last_seen":  p.last_seen,
                }
                for p in persons
            ]
    except Exception as e:
        logger.error(f"Error listing all persons: {e}")
        return list(memory_db.persons.values())
