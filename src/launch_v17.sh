#!/bin/bash
# v17: minute-token ShareNet4 d384x8, 200 passes, recipe from the station-holdout tests: much stronger background variety (loC) +
# 40% real-clock bank-3 backgrounds (loD), mild per-cell noise, 30% 2 s re-timing. One run gives local score + test predictions.
cd "$(dirname "$0")"
A="--d 384 --layers 8 --per_epoch 131072 --epochs 200 --lr 8e-4 --drop .05 --rough_p .5 --rough_max 1 --cell_jit_max .5 --p_seg .3 --p_cont .2 --p_zero .335 --p_ctrl .95 --p_ctrl_pos .8 --p_big_tilt .05 --bg_tilt 10 --bg_ripple 5 --bg_rough_max 4 --x_level 10 --bg3_frac .4 --every 10 --predict 1"
nohup python3 train16.py $A --seed 211 --tag v17 >> logs/v17.log 2>&1 &
V=$!
caffeinate -u -t 5 &
nohup caffeinate -d -i -w $V > /dev/null 2>&1 &
echo "$V" > logs/v17.pid
disown -a
