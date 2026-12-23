// assets/chip.js - draws the glowing AI chip inside every "kf-chip" box
// data-full="1" = whole sign-in screen. Without it = small chip on the Chat page.
(() => {
  const TAU = Math.PI * 2, ORANGE = "#FF7A3D", SKY = "#7FD4FF";

  // One wire per pin: straight out, a 45 degree bend, then straight again
  function makeWires(perSide) {
    const wires = [];
    for (let side = 0; side !== 4; side++) {
      for (let i = 0; i !== perSide; i++) {
        const u = (i / (perSide - 1) - 0.5) * 2;                 // -1 to 1 along the side
        const bend = 1.75 + (1 - Math.abs(u)) * 0.55, shift = u * 0.95;
        const end = 3.1 + ((i * 7 + side * 3) % 5) * 0.36;
        const path = [[1.2, u * 0.95], [bend, u * 0.95],
                      [bend + Math.abs(shift), u * 0.95 + shift], [Math.max(end, bend + 1.2), u * 0.95 + shift]];
        const turn = ([x, y]) => [[x, y], [-y, x], [-x, -y], [y, -x]][side];
        wires.push({ path: path.map(turn), phase: Math.random(), speed: 0.16 + Math.random() * 0.16,
                     inward: (i + side) % 2 === 0 });
      }
    }
    return wires;
  }

  // The point at distance u (0 to 1) along a wire
  function along(path, u) {
    const lengths = path.slice(1).map((p, i) => Math.hypot(p[0] - path[i][0], p[1] - path[i][1]));
    let left = u * lengths.reduce((a, b) => a + b, 0);
    for (let i = 0; i !== lengths.length; i++) {
      if (lengths[i] >= left || i === lengths.length - 1) {
        const k = lengths[i] ? Math.min(1, left / lengths[i]) : 0, a = path[i], b = path[i + 1];
        return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k];
      }
      left -= lengths[i];
    }
  }

  function start(box) {
    box.dataset.started = "1";
    const canvas = box.appendChild(document.createElement("canvas"));
    const ctx = canvas.getContext("2d");
    const full = box.dataset.full === "1";
    const wires = makeWires(3);
    const pages = [...Array(3)].map((_, i, all) => ({ phase: i / all.length, a: i * 2.4, r: 0.35 + (i % 3) * 0.28 }));

    function draw(t) {
      const W = canvas.clientWidth, H = canvas.clientHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
        canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
      }
      const phone = full && 900 >= W;
      const cx = !full || phone ? W / 2 : W * 0.725;
      const cy = phone ? H * 0.82 : full ? H * 0.545 : H * 0.64;
      const S = !full ? W * 0.16 : phone ? W * 0.2 : Math.min(W * 0.092, H * 0.165);

      const flat = () => ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      // Draw lying down on the board, at height z
      const lay = (z) => ctx.setTransform(dpr * S * 0.866, dpr * S * 0.5, -dpr * S * 0.866, dpr * S * 0.5, dpr * cx, dpr * (cy - z * S));
      const square = (half, r) => { ctx.beginPath(); ctx.roundRect(-half, -half, half * 2, half * 2, r); };

      flat(); ctx.globalAlpha = 1; ctx.clearRect(0, 0, W, H);
      if (full) {
        const sky = ctx.createRadialGradient(cx, cy, 0, cx, cy, Math.max(W, H) * 0.8);
        sky.addColorStop(0, "#0B1C45"); sky.addColorStop(0.35, "#081433");
        sky.addColorStop(0.7, "#060D22"); sky.addColorStop(1, "#060D22");
        ctx.fillStyle = sky; ctx.fillRect(0, 0, W, H);
      }

      // Wires, end pads and moving data
      lay(0); ctx.lineJoin = "round"; ctx.lineCap = "round";
      for (const w of wires) {
        const color = w.inward ? "#FF9A62" : "#6FB4F5";
        ctx.globalAlpha = full ? 0.42 : 0.5; ctx.strokeStyle = color; ctx.lineWidth = full ? 0.018 : 0.03;
        ctx.beginPath(); w.path.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)); ctx.stroke();
        const [ex, ey] = w.path[3];
        ctx.beginPath(); ctx.arc(ex, ey, 0.085, 0, TAU); ctx.stroke();
        const run = (t * w.speed + w.phase) % 1;
        for (let k = 0; k !== 16; k++) {                          // a bright head with a fading tail
          const u = run - k * 0.008;
          if (0 > u) break;
          const [x, y] = along(w.path, w.inward ? 1 - u : u);
          ctx.globalAlpha = 1 - k / 16; ctx.fillStyle = color;
          ctx.shadowColor = color; ctx.shadowBlur = k ? 0 : 22;
          ctx.beginPath(); ctx.arc(x, y, 0.05 - k * 0.0025, 0, TAU); ctx.fill();
        }
      }

      ctx.shadowBlur = 0;
      // Fade the wires out behind the words, so the text stays easy to read
      if (full) {
        flat(); ctx.globalAlpha = 1;
        const fade = phone ? ctx.createLinearGradient(0, H * 0.3, 0, H * 0.62) : ctx.createLinearGradient(W * 0.3, 0, W * 0.56, 0);
        fade.addColorStop(0, "rgba(5,12,34,.96)"); fade.addColorStop(1, "rgba(5,12,34,0)");
        ctx.fillStyle = fade; ctx.fillRect(0, 0, W, H);
        lay(0);
      }

      // Square ripples that spread over the board from under the chip
      ctx.strokeStyle = SKY; ctx.lineWidth = 0.03;
      for (let i = 0; i !== 3; i++) {
        const u = (t * 0.22 + i / 3) % 1;
        ctx.globalAlpha = 0.55 * (1 - u) * Math.min(1, u * 5);
        square(1.22 + u * 1.5, 0.16 + u * 0.3); ctx.stroke();
      }

      // Glow under the chip
      ctx.globalAlpha = 0.42 - 0.16 * Math.sin(t * 1.5);
      const glow = ctx.createRadialGradient(0, 0, 0.8, 0, 0, 2);
      glow.addColorStop(0, "rgba(255,122,61,.95)"); glow.addColorStop(1, "rgba(255,122,61,0)");
      ctx.fillStyle = glow; ctx.beginPath(); ctx.arc(0, 0, 2, 0, TAU); ctx.fill();

      // Base with metal pins
      ctx.globalAlpha = 1;
      for (let z = 0; 0.2 > z; z += 0.02) { lay(z); ctx.fillStyle = "#071B47"; square(1.22, 0.16); ctx.fill(); }
      lay(0.2); ctx.fillStyle = "#0F3278"; square(1.22, 0.16); ctx.fill();
      ctx.strokeStyle = "#5CAEFF"; ctx.lineWidth = 0.025; ctx.stroke();

      // The chip itself floats gently
      const lift = 0.46 + 0.16 * Math.sin(t * 1.5);
      for (let z = 0; 0.34 > z; z += 0.02) {
        lay(lift + z); ctx.fillStyle = z > 0.13 && 0.2 > z ? "#FF8A4F" : "#103C93"; square(0.9, 0.16); ctx.fill();
      }
      const top = lift + 0.34;
      lay(top);
      const face = ctx.createLinearGradient(-0.9, -0.9, 0.9, 0.9);
      face.addColorStop(0, "#4C97FF"); face.addColorStop(1, "#143F9C");
      ctx.fillStyle = face; square(0.9, 0.16); ctx.fill();
      ctx.strokeStyle = "#BFE6FF"; ctx.lineWidth = 0.025; ctx.stroke();
      ctx.globalAlpha = 0.45; square(0.74, 0.1); ctx.stroke(); ctx.globalAlpha = 1;

      // Flash: 1 at the moment a page lands, then fading
      const landed = Math.min(...pages.map((p) => (t * 0.11 + p.phase) % 1));
      const flash = Math.max(0, 1 - landed * 6);

      // Beam of light above the chip, with small sparks rising in it
      flat();
      const topY = cy - top * S, tall = S * (full ? 2.7 : 2);
      const beam = ctx.createLinearGradient(0, topY, 0, topY - tall);
      beam.addColorStop(0, `rgba(127,212,255,${0.24 + 0.25 * flash})`); beam.addColorStop(1, "rgba(127,212,255,0)");
      ctx.fillStyle = beam; ctx.beginPath();
      ctx.moveTo(cx - S * 1.05, topY); ctx.lineTo(cx - S * 1.35, topY - tall); ctx.lineTo(cx + S * 1.35, topY - tall);
      ctx.lineTo(cx + S * 1.05, topY); ctx.lineTo(cx, topY + S * 0.6); ctx.closePath(); ctx.fill();
      for (let i = 0; i !== 16; i++) {
        const u = (t * (0.1 + (i % 4) * 0.03) + i * 0.37) % 1, x = Math.sin(i * 12.9) * S * 0.95;
        ctx.globalAlpha = Math.sin(u * Math.PI) * 0.9; ctx.fillStyle = i % 3 ? "#BFE9FF" : "#FFB48A";
        ctx.beginPath(); ctx.arc(cx + x + Math.sin(t + i) * S * 0.06, topY - u * tall, S * 0.018, 0, TAU); ctx.fill();
      }

      // Network K on top
      lay(top); ctx.globalAlpha = 1;
      const dots = [[-0.3, -0.45], [-0.3, 0.45], [0.36, -0.45], [0.36, 0.45]];
      ctx.strokeStyle = "#F2F6FF"; ctx.lineWidth = 0.1;
      ctx.beginPath(); ctx.moveTo(-0.3, -0.45); ctx.lineTo(-0.3, 0.45);
      ctx.moveTo(0.36, -0.45); ctx.lineTo(-0.3, 0); ctx.lineTo(0.36, 0.45); ctx.stroke();
      ctx.fillStyle = "#BFE9FF";
      for (const [x, y] of dots) { ctx.beginPath(); ctx.arc(x, y, 0.12, 0, TAU); ctx.fill(); }
      ctx.fillStyle = ORANGE; ctx.shadowColor = ORANGE; ctx.shadowBlur = 30 + 50 * flash;
      ctx.beginPath(); ctx.arc(-0.3, 0, 0.17 + 0.08 * flash, 0, TAU); ctx.fill(); ctx.shadowBlur = 0;

      // PDF pages sinking into the chip
      const flying = pages.map((p) => ({ ...p, u: (t * 0.11 + p.phase) % 1 })).sort((a, b) => b.u - a.u);
      for (const p of flying) {
        const height = top + 0.12 + (1 - p.u) * (full ? 2.3 : 1.75), spread = p.r * (1 - p.u * p.u);
        lay(height);
        ctx.translate(Math.cos(p.a + t * 0.12) * spread, Math.sin(p.a + t * 0.12) * spread);
        ctx.rotate(Math.sin(p.a + t * 0.9) * 0.3);
        const size = 1 - p.u * 0.45;
        ctx.scale(size, size);
        ctx.globalAlpha = Math.min(1, p.u * 7, (1 - p.u) * 6);
        ctx.shadowColor = "rgba(3,10,34,.45)"; ctx.shadowBlur = full ? 24 : 8; ctx.shadowOffsetY = full ? 14 : 5;
        ctx.fillStyle = "#F2F6FF"; ctx.beginPath(); ctx.roundRect(-0.38, -0.5, 0.76, 1, [0.06, 0.2, 0.06, 0.06]); ctx.fill();
        ctx.shadowColor = "transparent"; ctx.shadowBlur = 0; ctx.shadowOffsetY = 0;
        for (let line = 0; line !== 5; line++) {
          ctx.fillStyle = line === 2 ? ORANGE : "#A9C4EE";
          ctx.fillRect(-0.27, -0.32 + line * 0.15, line === 4 ? 0.28 : 0.54, 0.055);
        }
      }
      flat(); ctx.globalAlpha = 1;
    }

    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    let previous = 0;
    function loop(ms) {
      if (!canvas.isConnected) return;  // the page changed, so stop drawing
      if (ms - previous > 30) { previous = ms; draw(still ? 20 : 20 + ms / 1000); }  // about 30 pictures a second
      requestAnimationFrame(loop);
    }
    requestAnimationFrame(loop);
  }

  // The box can appear a moment after this script, so look for it a few times
  let tries = 0;
  const timer = setInterval(() => {
    document.querySelectorAll("div.kf-chip:not([data-started])").forEach(start);
    if (++tries > 40) clearInterval(timer);
  }, 50);
})();
