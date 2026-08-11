================================================================

How to Run This Project:

1. Put the base layer and enhance layer bitstream files to ./bitstream/base and ./bitstream/enhance respectively.
2. cd ./scriptMain
3. Run python ./main.py

================================================================

Our Result:

AMS05
  PSNR before: [33.354902657018094, 32.47356390973943, 31.410535115309045, 30.43038560737588]
  PSNR after : [34.08451369267837, 33.06671262947797, 31.86145168212481, 30.67457324007117]
  Calculated BDrate = -35.006%

Procession:
  PSNR before: [37.600018340491154, 36.44567355492966, 34.848784681705226, 32.816347563985516]
  PSNR after : [38.79971802187439, 37.45253135363461, 35.52625248091708, 33.20016314807051]
  Calculated BDrate = -26.383%

WalkInPark:
  PSNR before: [35.88446626291224, 34.154505094684744, 32.31940736651056, 30.692211121619913]
  PSNR after : [37.27289226350649, 35.15997462511816, 33.059817901433014, 31.133455937367767]
  Calculated BDrate = -29.198%

Zombie
  PSNR before: [35.41576421597525, 33.68034442402233, 31.897469284990915, 30.348210033973228]
  PSNR after : [35.55761615531982, 33.82066801889277, 31.995449645115006, 30.40156303092217]
  Calculated BDrate = -4.899%


================================================================

About the Project Environment:

To set up for this project, create a python 3.10 environment and then run pip install -r requirements.txt

We run the project on a Windows machine with python 3.10.20 in an anaconda virtual environment. The packages listed in requirements.txt should be enough, but the full anaconda venv information is still provided in case there's any problem:

colorama==0.4.6
contourpy==1.3.2
cycler==0.12.1
filelock==3.25.2
fonttools==4.62.1
fsspec==2026.2.0
ImageIO==2.37.3
Jinja2==3.1.6
kiwisolver==1.5.0
MarkupSafe==3.0.3
matplotlib==3.10.8
mpmath==1.3.0
networkx==3.4.2
numpy==2.2.6
opencv-contrib-python==4.13.0.92
opencv-python==4.13.0.92
packaging==26.0
pillow==12.1.1
pyparsing==3.3.2
python-dateutil==2.9.0.post0
scipy==1.15.3
six==1.17.0
sympy==1.14.0
torch==2.11.0+cu128
torchvision==0.26.0+cu128
tqdm==4.67.3
typing_extensions==4.15.0