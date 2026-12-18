from fastapi import APIRouter, Depends

from backend.app.core.config import settings

from backend.app.dependencies import get_current_user

router = APIRouter(
    prefix="/config",
    tags=["Configuration"],
    dependencies=[Depends(get_current_user)]
)

@router.get("")
def get_configuration():

    return {
        "application": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "research_only": True,
        "risk_thresholds": {
            "low": settings.LOW_RISK_THRESHOLD,
            "high": settings.HIGH_RISK_THRESHOLD
        },
        "modalities": [
            "clinical_data",
            "chest_xray"
        ],
        "explainability_methods": [
            "SHAP",
            "Grad-CAM"
        ]
    }