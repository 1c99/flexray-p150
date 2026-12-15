#!/usr/bin/env bash
# Every sample of this package is CC0 and ships in code/tt_flexray/samples/; this only checks their sha256.
set -euo pipefail
cd "$(dirname "$0")/../tt_flexray/samples"
printf '%s  %s\n' \
  4cbbcf805291db949e4ff085ca3c7258b2823de21b2857ae684e6c91ff9a38a4 chest_pa_cc0.jpg \
  fc625315086c915ab0170a6bcb1fc93ffc58ab1cd2bdf331ec2710ee03192b35 hand_pa_cc0.jpg | shasum -a 256 -c -
