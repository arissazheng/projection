# Room Explorer research

The project report presents the interactive viewer and the capture, reconstruction, and interaction results. Build it from the instructions in [sites](../sites/README.md).

- [Free-space voting paper](../paper/free-space-voting.pdf) and its [Typst source](../paper/free-space-voting.typ) describe the experimental suppression method.
- [Thin-support pilot](../room_explorer/reproduce_thin_support.py) replays the evaluation with an extracted TUM Freiburg 1 desk sequence.
- [Object completion](../room_explorer/OBJECT_COMPLETION.md) documents the optional offline workflow for filling gaps in individual segmented objects.
- [Legacy prototypes](legacy/) contain the projector, pinch, support-editor, and rendered-contribution experiments. The gesture and support-editor prototypes have regression tests under `tests/`.

Install the Python evaluation dependencies with `python -m pip install -r research/requirements.txt`. Run the Python regression suite with `python -m unittest discover -s tests -p 'test_*.py'`.
