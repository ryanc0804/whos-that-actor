"""Scene -> show classifier (proposal step 3): data (data.py), training (train.py, needs the
`train` extra), and ONNX inference (infer.py).

The classifier looks at a whole frame with the faces greyed out and outputs a calibrated
probability for each of the TV shows it was trained on. shows.py turns that into a likelihood
ratio and combines it with the face evidence (step 5).

    common.py   preprocessing shared by training and inference: face masking, resize + normalize
    data.py     builds the dataset from TMDb (`wta scene-data`): shows, frames, face boxes, splits
    train.py    fine-tunes a torchvision backbone, calibrates it, exports ONNX (`wta scene-train`)
    infer.py    SceneClassifier: runs the exported model with onnxruntime (numpy/cv2 only)
"""
