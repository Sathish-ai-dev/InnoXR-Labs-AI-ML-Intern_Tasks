import asyncio
from sqlalchemy import text
from backend.app.database.database import async_session, init_db

async def clear_database():
    await init_db()
    async with async_session() as session:
        async with session.begin():
            print("Clearing database tables...")
            try:
                await session.execute(text("TRUNCATE TABLE tracking_history CASCADE;"))
                await session.execute(text("TRUNCATE TABLE embeddings CASCADE;"))
                await session.execute(text("TRUNCATE TABLE persons CASCADE;"))
                print("Successfully truncated tables in PostgreSQL.")
            except Exception as e:
                print(f"PostgreSQL truncation failed, trying DELETE FROM: {e}")
                try:
                    await session.execute(text("DELETE FROM tracking_history;"))
                    await session.execute(text("DELETE FROM embeddings;"))
                    await session.execute(text("DELETE FROM persons;"))
                    print("Successfully deleted all rows from tables.")
                except Exception as e2:
                    print(f"DELETE FROM failed: {e2}")

if __name__ == "__main__":
    asyncio.run(clear_database())
