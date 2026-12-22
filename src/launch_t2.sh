#!/bin/bash
# t2: band-token ShareNetT d384x8, 180 passes, same recipe as v17.
cd "$(dirname "$0")"
A="--arch T --d 384 --layers 8 --per_epoch 131072 --epochs 180 --lr 8e-4 --drop .05 --rough_p .5 --rough_max 1 --cell_jit_max .5 --p_seg .3 --p_cont .2 --p_zero .335 --p_ctrl .95 --p_ctrl_pos .8 --p_big_tilt .05 --bg_tilt 10 --bg_ripple 5 --bg_rough_max 4 --x_level 10 --bg3_frac .4 --every 10 --predict 1"
nohup python3 train16.py $A --seed 221 --tag t2 >> logs/t2.log 2>&1 &
V=$!
caffeinate -u -t 5 &
nohup caffeinate -d -i -w $V > /dev/null 2>&1 &
echo "$V" > logs/t2.pid
disown -a
