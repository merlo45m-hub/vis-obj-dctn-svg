# vis-obj v1 demo contract

Demo: image to SVG.

- Input: an image path (required), optional text prompt.
- Mandatory stages: object detection, SVG generation.
- Optional: memory. Off by default on Termux, because the Termux memory
  store is a mock, not a real retrieval store. Real memory lives on Shroot
  with ChromaDB.
- Out of scope for v1: 3D (the ONNX path is a stub and now fails loudly by
  design) and voice/audio (unverified).

Command:

    ./scripts/run_pipeline.sh <image> --no-3d --no-memory

If `python3` is not the interpreter with the project dependencies (some
agent shells use a different venv), point PYTHON at it first:
    PYTHON=/path/to/python3 ./scripts/run_pipeline.sh <image> --no-3d --no-memory

Output: the SVG is written to `tmp/pipeline_<task_id>.svg` and its path printed.

Success: the pipeline exits 0, reports detection results, and generates a
valid SVG.
Failure: any mandatory stage fails; the run exits non-zero and says which
stage failed.

Known limits: SVG quality depends on the ERNIE model and the detection
prompt; it is a drawing, not a precise illustration.