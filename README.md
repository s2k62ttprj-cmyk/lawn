# lawn

**Golden Acre**: a first-person tractor mowing game in one file. Open `index.html` in a browser (Three.js loads from a CDN).

| Key | Action |
| --- | --- |
| W A S D or arrows | Drive and steer |
| Space | Brake |
| M | Mower deck |
| B | Pick up or put away the bottle. While it is in his hand, the driver takes a sip or two every 12 seconds |
| P | Pause, graphics quality and frame rate |

The lawn belongs to a mansion estate. It starts as long grass (gold on the map), and mowing it leaves light and dark stripes that follow your direction of travel. Fountains, gardens and the drive all stand outside the fence.

Phones get on-screen controls. Run `LAWN.selfTest()` in the browser console to check terrain, deck alignment, mowing count, physics and hand contact.

## Changing it

`index.html` is generated, so edit `src/index.src.html` and then run `python3 tools/build.py`, which embeds everything in `assets/`.

- `tools/build_hand.py` makes the hand mesh and skin maps.
- `tools/solve_grips.py` works out the finger poses for the wheel, bottle, levers and key.
- `tools/build_textures.py` makes the photo textures. The `tree*` files were baked separately and have no script here.

See [CREDITS.md](CREDITS.md) for asset licences.
