# Wearable indoor localization literature analysis

This repository provides the publication data and plotting script for a quantitative summary of research on secure indoor localization of IoT wearables in healthcare.

## Repository contents

- `data/publications.csv` contains the 124 publications, their current citation keys, bibliographic information, and topic labels.
- `scripts/plot_literature_summary.py` reads that CSV and generates six individual vector panels, labelled (a)–(f), together with a combined PDF.
- `figures/` contains the corresponding reference PDF files.

## Generate the PDF files

Use Python 3.12. From the repository root, install the dependencies and run:

```sh
python -m pip install -r requirements.txt
python -B scripts/plot_literature_summary.py
```

The script writes the following files to `reproduced/`:

- `Publications_per_Year.pdf`
- `Positioning_Methods.pdf`
- `All_Algorithms.pdf`
- `Applications.pdf`
- `Sensors_Communication.pdf`
- `ML_DL_Algorithms.pdf`
- `literature_summary.pdf`

Use an empty output directory when running the script again, or remove the previous generated PDFs first. The script does not modify the publication CSV or the reference PDFs.

The reference PDFs use Arial. The script uses Arial when it is installed; otherwise, it uses Liberation Sans or Helvetica. A fallback font can cause small typographic differences while leaving the plotted data and panel layout unchanged.

## Citation and funding

Cite H. M. Asif, M. Elsanhoury, N. Tarhuni, and B. Al-Kharusi, *Secure Indoor Localization of IoT Wearables in Healthcare Applications: A Survey of Deep Learning and Adversarial Robustness*. Individual works are identified by their citation keys in `data/publications.csv`.

The research was supported by Sultan Qaboos University and the Ministry of Higher Education, Research and Innovation, Oman, grant RC/RG/ENG/ECE/24/183.
