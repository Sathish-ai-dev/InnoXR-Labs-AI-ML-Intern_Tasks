# AI-Powered Person Analysis & Re-Identification System

A production-grade AI-powered surveillance and intelligence system built to analyze live camera feeds, perform persistent multi-person tracking, extract dress colors, classify body types, estimate height, and re-identify individuals across time and cameras.

---

## Key Features

1. **Real-Time Person Detection & Tracking**: Leverages YOLO for human bounding box detection and a stable tracking coordinator to assign persistent Track IDs.
2. **Dress Color Detection**: Torso-region cropping with HSV Color Space analysis and KMeans clustering to map dominant colors to 11 standard labels.
3. **Body Type Classification**: Machine learning classifier identifying 4 distinct structural groups (`Slim`, `Average`, `Athletic`, `Heavy`).
4. **Height Estimation**: Perspective corrected height estimation utilizing focal length, camera height, and tilt parameters.
5. **Persistent Re-Identification (ReID)**: High-fidelity feature extraction using **OSNet_x1_0** architecture to output 512-dimensional embeddings, matched via pgvector Cosine Similarity search.
6. **Live Surveillance Dashboard**: Sleek React/Vite monitoring UI built with neon accents, real-time analytics graphs, activity lists, and database registries.

---

## Folder Structure

```
person-reid-system/
├── backend/
│   ├── app/
│   │   ├── detection/        # YOLO detector wrapper (detector.py)
│   │   ├── tracking/         # Frame-to-frame tracker (tracker.py)
│   │   ├── reid/             # OSNet architecture & embedder (osnet.py)
│   │   ├── color/            # Torso crop, HSV KMeans (color_detector.py)
│   │   ├── height/           # Geometric height calculations (height_estimator.py)
│   │   ├── body_type/        # Body classification (body_classifier.py)
│   │   ├── database/         # PostgreSQL SQLAlchemy interface (database.py)
│   │   ├── api/              # HTTP routers & WebSockets (router.py)
│   │   └── main.py           # FastAPI server entry point
│   ├── config/               # Settings configuration (config.py)
│   ├── tests/                # Test suites
│   └── requirements.txt      # Python dependencies
├── frontend/
│   ├── src/
│   │   ├── pages/            # Dashboard, DatabaseExplorer pages
│   │   ├── App.jsx           # Main React coordinator
│   │   ├── main.jsx          # DOM entry point
│   │   └── index.css         # Styling system
│   ├── package.json          # Node dependencies
│   ├── index.html            # Main markup page
│   └── vite.config.js        # Vite config & API reverse-proxy
├── docker/
│   ├── Dockerfile.backend
│   ├── Dockerfile.frontend
│   └── docker-compose.yml    # Database + Backend + Frontend Orchestrator
└── README.md
```

---

## Quick Start (Docker Deployment)

The entire application can be launched using Docker Compose. This automatically starts a PostgreSQL database with the `pgvector` extension, compiles the FastAPI backend, and runs the React dashboard.

### Prerequisites

* Docker installed
* Docker Compose installed

### Execution

1. Build and launch the containers:
   ```bash
   docker-compose -f docker/docker-compose.yml up --build
   ```

2. Access the React Dashboard:
   * URL: [http://localhost:5173](http://localhost:5173)

3. Access API Documentation (Swagger UI):
   * URL: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Local Execution Guide (Running Without Docker)

If you need to evaluate the system immediately without setting up Docker or a local PostgreSQL database, follow this simple execution path. The backend is configured to **automatically fall back to a zero-configuration SQLite/In-Memory database** if no PostgreSQL instance is detected.

### Step 1: Run the Backend API

1. Open your terminal at the **project root directory** (`E:\Person_Identification_System`).
   *If you are currently inside the `backend` folder, run `cd ..` to go back to the root.*
2. Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r backend/requirements.txt
   ```
4. Start the FastAPI development server:
   ```bash
   # IMPORTANT: Run this command from the project root folder (NOT the backend folder)
   python -m backend.app.main
   ```
   *The server starts on [http://localhost:8000](http://localhost:8000).*

   **Troubleshooting `ModuleNotFoundError: No module named 'backend'`**:
   If you see this error, it means your terminal is inside the `backend` directory instead of the project root directory. Simply run:
   ```bash
   cd ..
   python -m backend.app.main
   ```

### Step 2: Run the Frontend Dashboard

1. Open a new terminal window at the project root directory.
2. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```
3. Install dependencies:
   ```bash
   npm install
   ```
4. Launch the Vite development server:
   ```bash
   npm run dev
   ```
   *The React UI starts on [http://localhost:5173](http://localhost:5173).*

---

## Technical Project Summary & Submission Report

We have prepared a professional Word document summary of the project containing architecture descriptions, database schemas, feature enhancements, and test results.

* **Generate the Document**: Run this python command in your backend environment:
  ```bash
  python scratch/generate_summary.py
  ```
* **Download link**: When the FastAPI server is running, the report can be downloaded directly via:
  * Link: [http://localhost:8000/api/v1/download/summary](http://localhost:8000/api/v1/download/summary)

---

## Calibration Parameters

To calibrate height estimation parameters, update the following variables in the `.env` file (or docker-compose environment settings):

* `CAMERA_HEIGHT_CM`: Vertical distance from the camera center to the floor (e.g. `200.0` cm).
* `CAMERA_PITCH_DEG`: Tilt angle of the lens downward relative to the horizontal (e.g. `15.0` degrees).
* `CAMERA_FOCAL_LENGTH_PX`: Focal length of the camera in pixels (typically `600` to `1000` depending on resolution and lens width).

---

## Running Test Suites

We have built unit and integration tests to cover the core model wrappers, pipeline, and API endpoints.

To execute tests, run pytest from the backend workspace:
```bash
pytest backend/tests/
```
