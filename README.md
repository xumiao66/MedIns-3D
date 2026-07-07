# Medins-3D Hand Demo

This repository contains demo code for hand reconstruction, instrument segmentation, coarse 6DoF instrument pose estimation, and hand-instrument alignment.

## Data

相关数据开源在“通过网盘分享的文件：Medins-3D  
链接: https://pan.baidu.com/s/1MweLP5d3A6o6T1JZNY-y8Q”

Google Drive 版本之后开放。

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
