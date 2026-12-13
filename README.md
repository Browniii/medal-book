# Medal Book

An interactive 3D medal binder, built entirely from code: the cover art, spine script and summoning-circle
spread are generated as SVG, then bound into a three.js book that opens on load.

- `site/` is the page that gets deployed (`index.html`, textures, sky map, sounds).
- `tools/` holds the generators: `python tools/build.py tools .` then `python tools/summon.py tools site .`
- `book-*.svg` / `book-*.html` are the flat artwork previews.

Run locally: `python -m http.server 8765 --directory site`

## Using it
The book opens by itself to the spread, facing you; it leans toward your pointer. Tap once to turn and zoom it
freely; tap the pages to return to the spread, or tap the cover to close it and open it again.
Tap a medal in its pocket (Patch in the yellow one, Leak in the light blue one) to take it out: drag to turn it, scroll or pinch to zoom, tap to put it back.

## Credits
- Background shader: "Ether" by nimitz (2014), https://www.shadertoy.com/view/MsjSW3, CC BY-NC-SA 3.0.
  Because of it, this project is non-commercial.
- Sky light: "Kloofendal 48d Partly Cloudy", Poly Haven, CC0.
- Book and page sounds: oxidvideos (Pixabay); trimmed and levelled.
- Patch medal art: @KAFKELL.
- Leak medal art: @Leak_Squeaks.
- three.js r170 (MIT), bundled in site/vendor/three.
