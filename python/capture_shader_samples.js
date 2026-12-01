/* Capture GPU-vs-Python shader validation samples from the live page.
 *
 * Open the viewer (python serve_web.py), wait for `ready`, then paste this
 * whole file into the browser console.  It returns one JSON object; save that
 * text to a file and pass it to python/validate_shader.py.
 *
 * Why the zoom: the validator reconstructs each fragment from mip 0 with
 * bilinear filtering.  At the statewide view one screen pixel covers ~13
 * texels, so the GPU legitimately samples a mip level 3-4 and the two results
 * differ near every coast.  This snippet zooms until one screen pixel covers
 * half a texel, which forces mip 0 on every driver, and then samples pixel
 * centres in eight regions (deep basins, the repaired Straits, inland lakes).
 *
 * The returned `inlandFade` is the page's u_inlandFade for that zoom; pass it
 * to the validator as --inland-fade.
 */
(() => {
  state.playing = false;
  const views = [
    ["straits", -84.72, 45.86],
    ["michigan-deep", -87.00, 44.20],
    ["superior-deep", -87.40, 47.40],
    ["huron-deep", -82.20, 44.90],
    ["georgian-bay", -80.90, 45.30],
    ["torch-lake", -85.32, 45.02],
    ["houghton-lake", -84.76, 44.33],
    ["st-marys", -84.50, 46.30]
  ];
  const step = state.layers.gl.step;
  const spanNow = state.view.lonMax - state.view.lonMin;
  // Half a 6 arc-second texel per screen pixel -> derivative 0.5 -> mip 0.
  const targetSpan = 0.5 * state.pxW * step;
  state.zoom = state.zoom * spanNow / targetSpan;
  const t = Math.min(1, Math.max(0, (state.zoom - 1.8) / 1.4));
  const inlandFade = t * t * (3 - 2 * t);

  const out = [];
  for (const [tag, lon, lat] of views) {
    state.center = { lon, lat };
    applyView();
    lastKey = "";
    draw();
    const gl = state.gl;
    const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
    const px = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
    const v = state.view;
    for (let ys = 20; ys < h; ys += 41) {
      for (let xs = 20; xs < w; xs += 41) {
        // readPixels row 0 is the bottom of the screen.
        const i = ((h - 1 - ys) * w + xs) * 4;
        out.push({
          lon: +(v.lonMin + (xs + 0.5) / w * (v.lonMax - v.lonMin)).toFixed(7),
          lat: +(v.latMin + (1 - (ys + 0.5) / h) * (v.latMax - v.latMin)).toFixed(7),
          rgb: [px[i], px[i + 1], px[i + 2]],
          tag
        });
      }
    }
  }
  return {
    frame: state.frame,
    season: state.curIndex,
    zoom: state.zoom,
    inlandFade,
    samples: out
  };
})()
