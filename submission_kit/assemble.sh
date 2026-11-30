#!/bin/bash
# Assemble the Windows build kit: Submission/{Report/latex_source, Presentation, Code} + build_submission.ps1
set -e
P=/nfs_home/users/goel/experiments/InfAlign_with_BoN
K=$P/submission_kit
OUT=$K/CS_F317_endsem_kit
rm -rf "$OUT"; mkdir -p "$OUT/Submission/Report/latex_source" "$OUT/Submission/Presentation" "$OUT/Submission/Code"
cp -r $P/report_endsem/main.tex $P/report_endsem/main.sty $P/report_endsem/references.bib $P/report_endsem/figures "$OUT/Submission/Report/latex_source/"
PRES=$P/presentation/rl_project_presentation_updated.pdf
[ -f "$PRES" ] || PRES=$P/presentation/rl_project_presentation_original.pdf
cp "$PRES" "$OUT/Submission/Presentation/Presentation_Blending_BoN_WoN_InfAlign.pdf"
# Code: snapshot of the committed GitHub repository (git archive of HEAD) + link
(cd $P && git archive --format=tar --prefix=InfAlign-hybrid-rlhf-experiment/ HEAD) | tar -x -C "$OUT/Submission/Code"
cat > "$OUT/Submission/Code/GITHUB_LINK.txt" <<EOF
Code repository: https://github.com/Ashish-nice/InfAlign-hybrid-rlhf-experiment
Clone: git clone https://github.com/Ashish-nice/InfAlign-hybrid-rlhf-experiment.git
The folder InfAlign-hybrid-rlhf-experiment/ next to this file is a snapshot of that repository
(commit $(cd $P && git rev-parse --short HEAD)). Model weights are not included (see its README).
EOF
cp $K/build_submission.ps1 "$OUT/"
sed -i 's/$/\r/' "$OUT/build_submission.ps1"
(cd $K && rm -f CS_F317_endsem_kit.zip && /nfs_home/users/goel/.conda/envs/infalign-vllm/bin/python -c "
import shutil; shutil.make_archive('CS_F317_endsem_kit', 'zip', '.', 'CS_F317_endsem_kit')")
ls -la $K/CS_F317_endsem_kit.zip; du -sh "$OUT"
