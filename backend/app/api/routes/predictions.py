from io import BytesIO

from fastapi import (
    APIRouter,
    Depends,
    UploadFile,
    File,
    Form,
    HTTPException,
    Query,
    status
)

from PIL import Image, UnidentifiedImageError

from pydantic import ValidationError

from backend.app.dependencies import (
    get_current_user,
    get_prediction_service
)

from backend.app.schemas.prediction import (
    PredictionRequest,
    PredictionResponse
)

from backend.app.services.prediction_service import (
    PredictionService
)

router = APIRouter(
    prefix="/predictions",
    tags=["Predictions"],
    dependencies=[Depends(get_current_user)]
)

MAX_IMAGE_SIZE = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000

ALLOWED_IMAGE_TYPES = {
    "image/jpeg",
    "image/png"
}

@router.post(
    "",
    response_model=PredictionResponse,
    status_code=status.HTTP_201_CREATED
)
def create_prediction(
    payload: str = Form(...),
    image: UploadFile = File(...),
    service: PredictionService = Depends(
        get_prediction_service
    )
):

    try:

        request = PredictionRequest.model_validate_json(
            payload
        )

    except ValidationError as exc:

        raise HTTPException(
            status_code=422,
            detail=exc.errors(
                include_context=False,
                include_input=False,
                include_url=False
            )
        )

    if image.content_type not in ALLOWED_IMAGE_TYPES:

        raise HTTPException(
            status_code=415,
            detail="Only JPEG and PNG images are supported."
        )

    try:

        image_bytes = image.file.read(
            MAX_IMAGE_SIZE + 1
        )

    finally:

        image.file.close()

    if not image_bytes:

        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(image_bytes) > MAX_IMAGE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Image must not exceed 10 MB."
        )

    try:

        with Image.open(BytesIO(image_bytes)) as img:

            if img.format not in {"JPEG", "PNG"}:

                raise ValueError(
                    "Unsupported image format."
                )

            if img.width * img.height > MAX_IMAGE_PIXELS:

                raise ValueError(
                    "Image dimensions exceed the limit."
                )

            img.verify()

        with Image.open(BytesIO(image_bytes)) as img:

            img.load()

    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        ValueError
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image."
        )

    return service.create_prediction(
        request=request,
        image_bytes=image_bytes
    )

@router.get(
    "",
    response_model=list[PredictionResponse]
)
def get_predictions(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=100),
    service: PredictionService = Depends(
        get_prediction_service
    )
):

    return service.get_predictions(skip, limit)

@router.get(
    "/patient/{patient_id}",
    response_model=list[PredictionResponse]
)
def get_patient_predictions(
    patient_id: int,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=100),
    service: PredictionService = Depends(
        get_prediction_service
    )
):

    return service.get_patient_predictions(
        patient_id,
        skip,
        limit
    )

@router.get(
    "/{prediction_id}",
    response_model=PredictionResponse
)
def get_prediction(
    prediction_id: int,
    service: PredictionService = Depends(
        get_prediction_service
    )
):

    return service.get_prediction(
        prediction_id
    )