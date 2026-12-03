HYBRID QUANTUM–CLASSICAL DIAGRAMS

hybrid_quantum.pdf: compiled two-page overview.
hybrid_quantum.tex: complete document.
hybrid_styles.tex: reusable styles and diagram macro.
latent_diagram.tex: latent-constrained variant.
vqe_diagram.tex: warm-started full-angle VQE variant.

Compile from this directory:
  tectonic hybrid_quantum.tex
or:
  pdflatex hybrid_quantum.tex

To embed a diagram in another report, copy the three reusable .tex files
into that report's directory. In the preamble add:
  \usepackage{amsmath,amssymb,graphicx}
  \input{hybrid_styles.tex}

Then, in the document:
  \begin{figure}[htbp]
    \centering
    \resizebox{\linewidth}{!}{\input{latent_diagram.tex}}
    \caption{Proposed latent-constrained hybrid optimization.}
  \end{figure}

Replace latent_diagram.tex with vqe_diagram.tex for the second variant.
The graphics are schematic workflows, not plots of experimental results.
The reference state is generic: the local pilot uses a training-selected
computational determinant rather than a Hartree-Fock state.
