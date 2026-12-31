# VIGIL-R | Adaptive Fraud Detection & Risk Monitoring

<p align="center">
  <strong>An intelligent fraud-monitoring and risk-evaluation platform</strong>
</p>

<p align="center">
  <a href="https://vigil-r-frontend.onrender.com/">Live Demo</a> •
  <a href="https://vigil-r.onrender.com/docs">API Documentation</a> •
  <a href="https://github.com/Srushtiii06/VIGIL-R">GitHub Repository</a>
</p>

---

## Overview

**VIGIL-R** is a fraud detection and risk-monitoring project designed to support the evaluation of machine-learning-based fraud detection systems.

The platform combines a web-based dashboard with a FastAPI backend to present evaluation reports, analytical visualizations, and investigation-related information.

It brings together fraud-monitoring results across multiple datasets in one interface, making it easier to explore model evaluation outputs and understand system performance.

## Live Application

| Component | Link |
|---|---|
| Web Application | https://vigil-r-frontend.onrender.com/ |
| Backend API | https://vigil-r.onrender.com/ |
| API Documentation | https://vigil-r.onrender.com/docs |

## Key Features

- **Fraud Monitoring Dashboard:** Centralized interface for exploring fraud detection and evaluation information.
- **Multi-Dataset Support:** Organized evaluation results for IEEE-CIS, PaySim, and ULB datasets.
- **Evaluation Reports:** Access to saved reports and model evaluation outputs.
- **Data Visualization:** Graphical representation of analytical and evaluation results.
- **Investigation Database:** SQLite-based storage for investigation-related information.
- **REST API:** FastAPI backend for serving reports and application data.
- **Web Interface:** React-based frontend for interacting with the platform.

## Supported Datasets

| Dataset | Description |
|---|---|
| IEEE-CIS | IEEE-CIS Fraud Detection dataset |
| PaySim | Synthetic mobile-money transaction dataset |
| ULB | Credit card fraud detection dataset |

## Technology Stack

### Frontend
- React
- JavaScript
- Vite
- Recharts
- Lucide React
- CSS

### Backend
- Python
- FastAPI
- Uvicorn
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib

### Database and Tools
- SQLite
- Git and GitHub
- Render

## System Architecture

```text
              USER
                |
                v
       REACT WEB APPLICATION
                |
                | HTTP / REST API
                v
          FASTAPI BACKEND
                |
       +--------+---------+
       |        |         |
       v        v         v
    REPORTS  DATABASE  ML INFERENCE
       |        |         |
       v        v         v
   Evaluation  SQLite   Model
   Results    Storage  Artifacts
       |
       v
   Dashboard
  Visualizations
```

## Project Structure

```text
VIGIL-R/
│
├── app/
│   └── main.py
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── lib/
│   │   └── ...
│   ├── package.json
│   └── index.html
│
├── src/
│   ├── encoding/
│   ├── models/
│   └── ...
│
├── results/
│   └── dev/
│
├── requirements.txt
├── .python-version
├── .gitignore
└── README.md
```

## Local Setup

### Prerequisites

- Python 3.12
- Node.js and npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/Srushtiii06/VIGIL-R.git
cd VIGIL-R
```

### 2. Set up the Python environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

Install backend dependencies:

```bash
pip install -r requirements.txt
```

### 3. Start the backend

```bash
uvicorn app.main:app --reload
```

Backend runs at:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 4. Start the frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

The frontend runs at:

`http://localhost:5173`

## API

The backend exposes REST endpoints through FastAPI.

| Endpoint | Purpose |
|---|---|
| `/` | API welcome response |
| `/api/health` | Backend health and availability information |
| `/docs` | Interactive API documentation |

Additional application endpoints are documented in the Swagger interface.

## Deployment

The application is deployed using Render.

- **Frontend:** Render Static Site
- **Backend:** Render Web Service
- **Frontend framework:** React + Vite
- **Backend framework:** FastAPI

The frontend communicates with the deployed backend through its REST API.

## Current Development Status

- [x] React frontend deployed
- [x] FastAPI backend deployed
- [x] Frontend-backend connectivity configured
- [x] Evaluation reports available through the backend
- [x] SQLite database initialized
- [ ] Verify deployment availability of trained model artifacts
- [ ] Complete end-to-end model inference verification
- [ ] Further improve dashboard usability and visual design

## Future Improvements

- Improved dashboard experience and navigation.
- More intuitive fraud investigation workflows.
- Enhanced model evaluation and comparison.
- Improved deployment and model artifact management.
- Additional analytical visualizations.

## Author

**Srushti Bhombe**

Computer Science and Engineering  
VIT-AP University

- GitHub: [@Srushtiii06](https://github.com/Srushtiii06)
- LinkedIn: [Srushti Bhombe](https://linkedin.com/in/srushti-bhombe-929224365)

---

<p align="center">
  <strong>VIGIL-R — Fraud Detection, Risk Evaluation & Monitoring</strong>
</p>
