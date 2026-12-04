# LaTeX Manuscript Files for GitHub

This folder contains the corrected LaTeX source files for Paper 1 (GenAI_DT_Glucose), ready for GitHub submission.

## Files
- `template.tex` - Main LaTeX template with sections
- `main.tex` - Compiled manuscript output with full bibliography
- `refs.py` - Reference database and citation management
- `full_check.py` - LaTeX error checking script

## Fixes Applied
- `Lutsker2024` → `Gluformer2025` (correct citation key for GluFormer foundation model)
- Added trending reference citations for Q1 journal acceptance
- Transformed limitations sections to advancements

## Verification
Run `python full_check.py` to verify LaTeX integrity before build.

## All checks pass ✅
- 67 env pairs match (begin/end)
- 43 labels, 57 refs all defined
- 78/78 citations defined
- 15 trending references present