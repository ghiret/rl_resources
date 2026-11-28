#!/bin/bash
set -e

# Compile the LaTeX document with bibliography
pdflatex policy_gradient_methods.tex
bibtex policy_gradient_methods
pdflatex policy_gradient_methods.tex
pdflatex policy_gradient_methods.tex

echo "PDF generated: policy_gradient_methods.pdf"