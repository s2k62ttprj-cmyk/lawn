# lawn

**Golden Acre**: a third-person tractor mowing game in one file. Open `index.html` in a browser (Three.js loads from a CDN).

| Key | Action |
| --- | --- |
| W A S D or arrows | Drive and steer |
| Space | Brake |
| M | Mower deck |
| E | Empty the trolley, when stopped beside the compost bay |
| B | Pick up or put away the can of Coke. While it is in his hand, the driver takes a sip or two every 12 seconds |
| V | Switch between the outside view and the driver's seat (the camera button on phones) |
| Drag, scroll or pinch | Look around, move closer or farther |
| P | Pause, graphics quality and frame rate |

The lawn belongs to a mansion estate. It starts as long grass (gold on the map), and mowing it leaves light and dark stripes that follow your direction of travel. Fountains, gardens and the drive all stand outside the fence.

Cut grass is blown into the trolley behind the tractor. A load is about a tenth of the lawn. When it is full the mower stops cutting until you pull up beside the compost bay on the west side (an arrow and the map show the way) and tip it.

Birds come and go at random: robins, goldfinches, blue tits, swallows, magpies, wood pigeons and a buzzard. Some land on the bonnet, fenders, trolley or fence, and leave when the tractor moves off or comes close.

Phones get on-screen controls. Run `LAWN.selfTest()` in the browser console to check terrain, deck alignment, mowing count, physics, the trolley, birds and hand contact, and `LAWN.testChase()` to check the outside camera and the driver's body.

## Changing it

`index.html` is generated, so edit `src/index.src.html` and then run `python3 tools/build.py`, which embeds everything in `assets/`.

- `tools/build_hand.py` makes the hand mesh and skin maps.
- `tools/build_driver.py` makes the whole driver for the outside view from MakeHuman data, which is not included here.
- `tools/solve_grips.py` works out the finger poses for the wheel, can, levers and key.
- `tools/build_textures.py` makes the photo textures. The `tree*` files were baked separately and have no script here.

See [CREDITS.md](CREDITS.md) for asset licences.
