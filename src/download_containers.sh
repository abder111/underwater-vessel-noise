#!/bin/bash
# Download VTUAD v1.3.2 per-class container WAV archives (public, CC BY 4.0), verify md5, convert to 2 s band power, delete raw audio.
taskpolicy -B -p $$ 2>/dev/null
W="$(cd "$(dirname "$0")" && pwd)"; C="$W/../external/vtuad/containers"; mkdir -p "$C"
python3 - > "$C/md5.txt" <<PY
import json, urllib.request
d=json.load(urllib.request.urlopen('https://zenodo.org/api/records/23037895'))
for f in d['files']:
    if f['key'].startswith('vtuad_wav_'): print(f['key'],f['checksum'].split(':')[1])
PY
for cls in pilotvessel rescue tanker sailing dredger cargo passengership pleasurecraft fishing other background tug; do
  OUT="$W/vtuad_cont_$cls.npz"
  [ -f "$OUT" ] && continue
  D="$C/$cls"; mkdir -p "$D"; Z="$D/a.zip"
  want=$(grep "vtuad_wav_$cls.zip" "$C/md5.txt" | cut -d' ' -f2)
  for try in $(seq 1 60); do
    # a stalled connection (e.g. after the Mac sleeps) is dropped after 2 minutes under 1 kB/s; the next try resumes where it stopped
    if curl -sL -C - --speed-limit 1000 --speed-time 120 -o "$Z" "https://zenodo.org/records/23037895/files/vtuad_wav_$cls.zip?download=1"; then
      got=$(md5 -q "$Z"); [ "$got" = "$want" ] && break
      echo "$cls md5 mismatch, restarting file"; rm -f "$Z"
    else
      got=""; sleep 15
    fi
  done
  [ "$got" = "$want" ] || { echo "FAILED $cls"; continue; }
  (cd "$D" && unzip -q -o a.zip -d wav && rm -f a.zip)
  unzip_list=$(find "$D/wav" -name "*.wav" | wc -l)
  (cd "$W" && python3 -I convert_vtuad.py "$D/wav" "$W/../external/vtuad/metadata.csv" "$OUT" | tail -2)
  rm -rf "$D/wav"
  echo "$(date '+%H:%M') done $cls files $unzip_list"
done
echo ALLDONE
