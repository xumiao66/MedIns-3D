# Medins-3D Demo

This repository contains part of the demo code for hand reconstruction, instrument segmentation, coarse 6DoF instrument pose estimation, and hand-instrument alignment.

## Data

The related data is publicly available via Baidu Netdisk:

Shared file: Medins-3D  
Link: https://pan.baidu.com/s/1MweLP5d3A6o6T1JZNY-y8Q

The Google Drive version will be released later.

## Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the demo:

```bash
python demo.py --img_folder images --out_folder out_demo
```

The demo outputs rendered hand results, hand-instrument alignment visualization, and scene metadata JSON files.
