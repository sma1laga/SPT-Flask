// Winter look of the top bar: a night scene with stars, moon, snowy firs, a cabin
// and a passing sleigh. It is drawn on a canvas that sits between the header
// background and the navigation and never takes pointer events. The bar colours
// are in winter.css; WINTER_THEME in main.py switches the whole look on and off.
// A small switch in the corner of the sky pauses the animation for good, across
// pages, for anyone who finds it distracting.
(function () {
  "use strict";

  const header = document.querySelector(".winter-header");
  if (!header) return;

  const TAU = Math.PI * 2;
  const MIN_FRAME_MS = 12; // Holds 120/144 Hz screens near 60 redraws per second.
  const MAX_STEP_S = 0.05; // Coming back to a hidden tab must not make things jump.
  const MAX_PIXEL_RATIO = 2;
  const BAR_PIXELS_PER_FLAKE = 46;
  const BAR_PIXELS_PER_STAR = 16;
  const FLIGHT_SPEED = 125;
  const FIRST_FLIGHT_S = 3;
  const TEAM_LENGTH = 92;
  const REINDEER_OFFSETS = [34, 56, 78];
  const REINDEER_COLOR = "#d3a772";
  const PAUSE_STORAGE_KEY = "winterPaused";

  const canvas = document.createElement("canvas");
  canvas.className = "winter-canvas";
  canvas.setAttribute("aria-hidden", "true");
  header.prepend(canvas);
  const ctx = canvas.getContext("2d");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  const pauseButton = document.createElement("button");
  pauseButton.type = "button";
  pauseButton.className = "winter-pause";
  header.append(pauseButton);

  let paused = localStorage.getItem(PAUSE_STORAGE_KEY) === "true";
  let width = 0;
  let height = 0;
  let landscape = null;
  let chimney = null;
  let stars = [];
  let flakes = [];
  let smoke = [];
  let sparkles = [];
  let clock = 0;
  let nextFlight = FIRST_FLIGHT_S;
  let sleighX = null;
  let frameId = 0;
  let lastFrame = 0;

  const rand = (low, high) => low + Math.random() * (high - low);
  const lerp = (from, to, amount) => from + (to - from) * amount;
  const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
  const isStill = () => paused || reducedMotion.matches;

  const hills = (x) => height - 20 - 5 * Math.sin(x / 170 + 0.6) - 3 * Math.sin(x / 67 + 2.1);
  const ground = (x) => height - 7 - 2.2 * Math.sin(x / 120 + 1.3) - 1.2 * Math.sin(x / 47 + 0.4);
  const flightPath = (x) => 26 + 7 * Math.sin(x / 170);

  // Every navigation reloads this script, so anything that is meant to stay in
  // place (stars, trees) has to come out the same on each page.
  function seededRandom(seed) {
    return () => {
      seed = (seed + 0x6d2b79f5) | 0;
      let mixed = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      mixed = (mixed + Math.imul(mixed ^ (mixed >>> 7), 61 | mixed)) ^ mixed;
      return ((mixed ^ (mixed >>> 14)) >>> 0) / 4294967296;
    };
  }

  // The stretch of the bar between the logo and the navigation.
  function freeGap() {
    const bar = header.getBoundingClientRect();
    const toggle = header.querySelector(".nav-toggle");
    const rightNeighbour = toggle.offsetParent ? toggle : header.querySelector(".main-nav");
    return {
      left: header.querySelector(".logo a").getBoundingClientRect().right - bar.left,
      right: rightNeighbour.getBoundingClientRect().left - bar.left,
    };
  }

  // Traces the area between a curve and a bottom edge, ready to fill.
  function traceBelow(g, bottom, curve) {
    const step = 3;
    g.beginPath();
    g.moveTo(-step, bottom);
    for (let x = -step; x <= width + step; x += step) {
      g.lineTo(x, curve(x));
    }
    g.lineTo(width + step, bottom);
    g.closePath();
  }

  function drawMoon(g, x, y, radius) {
    const halo = g.createRadialGradient(x, y, radius, x, y, radius * 3.6);
    halo.addColorStop(0, "rgba(255, 244, 205, 0.34)");
    halo.addColorStop(1, "rgba(255, 244, 205, 0)");
    g.fillStyle = halo;
    g.fillRect(x - radius * 4, y - radius * 4, radius * 8, radius * 8);
    g.fillStyle = "#fdf6d8";
    g.beginPath();
    g.arc(x, y, radius, 0, TAU);
    g.fill();
    g.fillStyle = "rgba(208, 196, 150, 0.45)";
    [[-0.32, -0.25, 0.2], [0.3, 0.1, 0.27], [-0.1, 0.45, 0.14]].forEach(([dx, dy, size]) => {
      g.beginPath();
      g.arc(x + dx * radius, y + dy * radius, size * radius, 0, TAU);
      g.fill();
    });
  }

  function drawFir(g, x, base, size, bodyColor, snowColor) {
    g.fillStyle = "#0a1a2c";
    g.fillRect(x - size * 0.05, base - size * 0.16, size * 0.1, size * 0.18);
    const tiers = size > 24 ? 4 : 2;
    for (let tier = tiers; tier >= 1; tier -= 1) {
      const share = tier / tiers;
      const bottom = base - size * 0.1 - size * 0.9 * (1 - share);
      const top = bottom - size * lerp(0.36, 0.48, share);
      const half = size * lerp(0.17, 0.38, share);
      g.beginPath();
      g.moveTo(x, top);
      g.lineTo(x + half, bottom);
      g.quadraticCurveTo(x, bottom - size * 0.08, x - half, bottom);
      g.closePath();
      g.fillStyle = bodyColor;
      g.fill();

      if (snowColor && (tier === 1 || tiers > 2)) {
        const capHeight = (bottom - top) * 0.58;
        const capHalf = half * 0.58;
        g.beginPath();
        g.moveTo(x, top);
        g.lineTo(x + capHalf, top + capHeight);
        g.quadraticCurveTo(x + capHalf * 0.5, top + capHeight * 0.68, x + capHalf * 0.1, top + capHeight * 0.92);
        g.quadraticCurveTo(x - capHalf * 0.4, top + capHeight * 0.66, x - capHalf, top + capHeight);
        g.closePath();
        g.fillStyle = snowColor;
        g.fill();
      }
    }
  }

  function drawCabin(g, x, base) {
    g.fillStyle = "#2a2230";
    g.fillRect(x + 4.5, base - 25, 3.6, 10);
    g.fillStyle = "#4a3238";
    g.fillRect(x - 11, base - 12, 22, 12.5);
    g.fillStyle = "#ffd071";
    g.fillRect(x - 7, base - 9, 5, 5);
    g.fillRect(x + 2, base - 9, 5, 5);
    g.fillStyle = "#4a3238";
    g.fillRect(x - 4.8, base - 9, 0.6, 5);
    g.fillRect(x + 4.2, base - 9, 0.6, 5);
    g.beginPath();
    g.moveTo(x - 15, base - 10.5);
    g.lineTo(x, base - 23);
    g.lineTo(x + 15, base - 10.5);
    g.quadraticCurveTo(x, base - 13.5, x - 15, base - 10.5);
    g.closePath();
    g.fillStyle = "#eef5fe";
    g.fill();
  }

  // Everything that never moves, painted once per bar size. The moon and the
  // tall trees go into the free space, where no text has to stay readable.
  function paintLandscape(ratio) {
    const layer = document.createElement("canvas");
    layer.width = canvas.width;
    layer.height = canvas.height;
    const g = layer.getContext("2d");
    g.scale(ratio, ratio);
    const random = seededRandom(1224);
    const gap = freeGap();
    const gapWidth = gap.right - gap.left;
    const inGap = (x) => x > gap.left + 8 && x < gap.right - 8;
    const roomForCabin = gapWidth > 150;

    const moonRadius = clamp(gapWidth / 2 - 6, 7, 13);
    const moonX = gap.left + gapWidth * (roomForCabin ? 0.66 : 0.5);
    drawMoon(g, moonX, 26, moonRadius);

    traceBelow(g, height, hills);
    g.fillStyle = "#1a3768";
    g.fill();
    for (let x = 4; x < width; x += lerp(7, 19, random())) {
      drawFir(g, x, hills(x) + 2, lerp(8, 15, random()), "#142c55", null);
    }

    const snow = g.createLinearGradient(0, height - 12, 0, height + 1);
    snow.addColorStop(0, "#fbfdff");
    snow.addColorStop(1, "#dbe8f8");
    traceBelow(g, height + 1, ground);
    g.fillStyle = snow;
    g.fill();

    const cabinX = gap.left + gapWidth * 0.3;
    for (let x = 10; x < width; x += lerp(20, 44, random())) {
      const nearCabin = roomForCabin && Math.abs(x - cabinX) < 24;
      const tall = inGap(x) && Math.abs(x - moonX) > moonRadius + 12;
      const size = tall ? lerp(30, 46, random()) : lerp(11, 17, random());
      if (!nearCabin) {
        drawFir(g, x, ground(x) + 1.5, size, "#0e2c40", "#e6f0fc");
      }
    }

    chimney = null;
    if (roomForCabin) {
      const base = ground(cabinX) + 1.5;
      drawCabin(g, cabinX, base);
      chimney = { x: cabinX + 6.3, y: base - 26 };
    }
    return layer;
  }

  function createStars() {
    const random = seededRandom(77);
    return Array.from({ length: Math.round(width / BAR_PIXELS_PER_STAR) }, () => ({
      x: random() * width,
      y: random() * (height - 24),
      radius: lerp(0.4, 1, random()),
      rate: lerp(0.6, 2, random()),
      phase: random() * TAU,
    }));
  }

  function drawStars(t) {
    ctx.fillStyle = "#ffffff";
    for (const star of stars) {
      ctx.globalAlpha = 0.45 + 0.45 * Math.sin(t * star.rate + star.phase);
      ctx.beginPath();
      ctx.arc(star.x, star.y, star.radius, 0, TAU);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  function drawSmoke(dt) {
    if (!chimney) return;
    if (Math.random() < dt * 4) {
      smoke.push({ x: chimney.x, y: chimney.y, age: 0 });
    }
    ctx.fillStyle = "#dfe8f5";
    smoke = smoke.filter((puff) => {
      puff.age += dt;
      puff.y -= 7 * dt;
      puff.x += (2.5 + 2 * Math.sin(puff.age * 1.7)) * dt;
      ctx.globalAlpha = 0.3 * (1 - puff.age / 3.6);
      ctx.beginPath();
      ctx.arc(puff.x, puff.y, 1.1 + puff.age * 1.3, 0, TAU);
      ctx.fill();
      return puff.age < 3.5;
    });
    ctx.globalAlpha = 1;
  }

  function drawReindeer(x, y, stride) {
    const reach = 0.55 * Math.sin(stride);
    const leg = (hipX, hipY, angle) => {
      ctx.moveTo(hipX, hipY);
      ctx.lineTo(hipX + 5.2 * Math.cos(angle), hipY + 5.2 * Math.sin(angle));
    };
    ctx.save();
    ctx.translate(x, y);
    ctx.beginPath();
    ctx.ellipse(0, 0, 6.4, 2.7, -0.06, 0, TAU);
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(4.6, -0.8);
    ctx.lineTo(7.6, -4.8);
    ctx.stroke();
    ctx.beginPath();
    ctx.ellipse(9, -5.4, 2.5, 1.4, 0.2, 0, TAU);
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.beginPath();
    leg(4.2, 1.2, 0.75 - reach);
    leg(2.8, 1.6, 1.05 - reach);
    leg(-4.4, 1.2, 2.45 + reach);
    leg(-3, 1.6, 2.2 + reach);
    ctx.moveTo(-6, -0.8);
    ctx.lineTo(-7.8, -2.4);
    ctx.moveTo(7.8, -6.3);
    ctx.lineTo(6.3, -9.8);
    ctx.moveTo(7, -8.2);
    ctx.lineTo(8.9, -9.9);
    ctx.moveTo(6.6, -9);
    ctx.lineTo(4.7, -10.3);
    ctx.stroke();
    ctx.restore();
  }

  function drawSleigh(x, y) {
    ctx.save();
    ctx.translate(x, y);
    // Santa and the sack sit behind the front of the sleigh.
    ctx.fillStyle = "#b98a54";
    ctx.beginPath();
    ctx.ellipse(-8, -4.5, 4, 4.4, 0, 0, TAU);
    ctx.fill();
    ctx.fillStyle = "#e23b33";
    ctx.beginPath();
    ctx.ellipse(0.5, -4.2, 3.6, 4.2, 0, 0, TAU);
    ctx.fill();
    ctx.fillStyle = "#ffe0c2";
    ctx.beginPath();
    ctx.arc(1.3, -9.3, 2, 0, TAU);
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(2.4, -8.1, 1.6, 0, TAU);
    ctx.fill();
    ctx.fillStyle = "#e23b33";
    ctx.beginPath();
    ctx.moveTo(-0.9, -10.2);
    ctx.quadraticCurveTo(0.8, -13.8, 3.2, -10.6);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#c62828";
    ctx.beginPath();
    ctx.moveTo(-12, -3.4);
    ctx.quadraticCurveTo(-12.4, 2.6, -7, 2.6);
    ctx.lineTo(5.5, 2.6);
    ctx.quadraticCurveTo(10.6, 2.2, 11.2, -3.6);
    ctx.quadraticCurveTo(8, -0.8, 4, -0.8);
    ctx.lineTo(-6, -0.8);
    ctx.quadraticCurveTo(-9.5, -0.8, -12, -3.4);
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = "#ffd98a";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(-12, 5.4);
    ctx.lineTo(7.5, 5.4);
    ctx.quadraticCurveTo(12.5, 5.4, 13.4, 1.4);
    ctx.moveTo(-6.5, 5.4);
    ctx.lineTo(-6.5, 2.6);
    ctx.moveTo(3.5, 5.4);
    ctx.lineTo(3.5, 2.6);
    ctx.stroke();
    ctx.restore();
  }

  function updateFlight(dt) {
    clock += dt;
    if (sleighX === null && clock >= nextFlight) {
      sleighX = -TEAM_LENGTH - 20;
    }
    if (sleighX !== null) {
      sleighX += FLIGHT_SPEED * dt;
      if (Math.random() < dt * 40) {
        sparkles.push({ x: sleighX - 12, y: flightPath(sleighX) + rand(-2, 6), age: 0, life: rand(0.5, 1.3) });
      }
      if (sleighX > width + 30) {
        sleighX = null;
        nextFlight = clock + rand(22, 34);
      }
    }
    sparkles = sparkles.filter((sparkle) => {
      sparkle.age += dt;
      sparkle.y += 7 * dt;
      return sparkle.age < sparkle.life;
    });
  }

  function drawFlight(t) {
    ctx.fillStyle = "#ffe39a";
    for (const sparkle of sparkles) {
      ctx.globalAlpha = 1 - sparkle.age / sparkle.life;
      ctx.fillRect(sparkle.x, sparkle.y, 1.3, 1.3);
    }
    ctx.globalAlpha = 1;
    if (sleighX === null) return;

    ctx.strokeStyle = "rgba(255, 233, 190, 0.75)";
    ctx.lineWidth = 0.6;
    ctx.beginPath();
    ctx.moveTo(sleighX + 12, flightPath(sleighX) + 1);
    REINDEER_OFFSETS.forEach((offset) => {
      ctx.lineTo(sleighX + offset + 5, flightPath(sleighX + offset) - 1);
    });
    ctx.stroke();

    const stride = (index) => t * 9 + index * 1.4;
    const bob = (index) => 1.2 * Math.sin(stride(index));
    ctx.fillStyle = REINDEER_COLOR;
    ctx.strokeStyle = REINDEER_COLOR;
    REINDEER_OFFSETS.forEach((offset, index) => {
      const x = sleighX + offset;
      drawReindeer(x, flightPath(x) + bob(index), stride(index));
    });

    const lead = REINDEER_OFFSETS.length - 1;
    const leadX = sleighX + REINDEER_OFFSETS[lead];
    ctx.fillStyle = "#ff4b3e";
    ctx.beginPath();
    ctx.arc(leadX + 11.4, flightPath(leadX) + bob(lead) - 5.1, 1.1, 0, TAU);
    ctx.fill();

    drawSleigh(sleighX, flightPath(sleighX));
  }

  // Near flakes are larger, brighter and faster than far ones; the nearest are
  // drawn as six-armed crystals.
  function spawnFlake(anywhere) {
    const depth = Math.random();
    return {
      x: rand(0, width),
      y: anywhere ? rand(0, height) : rand(-12, -4),
      radius: lerp(0.6, 1.9, depth * depth),
      crystal: depth > 0.9 ? rand(3.4, 4.8) : 0,
      fall: lerp(7, 22, depth),
      sway: rand(4, 13),
      swayRate: rand(0.4, 1),
      phase: rand(0, TAU),
      spin: rand(-0.7, 0.7),
      alpha: lerp(0.3, 0.92, depth),
    };
  }

  function updateSnow(t, dt) {
    const wind = 5 * Math.sin(t * 0.17) + 3 * Math.sin(t * 0.41 + 1);
    flakes.forEach((flake, index) => {
      flake.y += flake.fall * dt;
      flake.x += (wind + flake.sway * Math.cos(t * flake.swayRate + flake.phase)) * dt;
      if (flake.x < -8) flake.x += width + 16;
      if (flake.x > width + 8) flake.x -= width + 16;
      if (flake.y >= ground(flake.x)) flakes[index] = spawnFlake(false);
    });
  }

  function drawCrystal(x, y, radius, angle) {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle);
    ctx.beginPath();
    for (let arm = 0; arm < 6; arm += 1) {
      ctx.moveTo(0, 0);
      ctx.lineTo(radius, 0);
      ctx.moveTo(radius * 0.58, 0);
      ctx.lineTo(radius * 0.86, radius * 0.26);
      ctx.moveTo(radius * 0.58, 0);
      ctx.lineTo(radius * 0.86, -radius * 0.26);
      ctx.rotate(TAU / 6);
    }
    ctx.stroke();
    ctx.restore();
  }

  function drawSnow(t) {
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 0.75;
    for (const flake of flakes) {
      ctx.globalAlpha = flake.alpha;
      if (flake.crystal) {
        drawCrystal(flake.x, flake.y, flake.crystal, flake.phase + t * flake.spin);
      } else {
        ctx.beginPath();
        ctx.arc(flake.x, flake.y, flake.radius, 0, TAU);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
  }

  function render(t, dt) {
    ctx.clearRect(0, 0, width, height);
    drawStars(t);
    ctx.drawImage(landscape, 0, 0, width, height);
    drawSmoke(dt);
    updateFlight(dt);
    drawFlight(t);
    updateSnow(t, dt);
    drawSnow(t);
  }

  function tick(now) {
    frameId = requestAnimationFrame(tick);
    if (now - lastFrame < MIN_FRAME_MS) return;
    const dt = Math.min((now - lastFrame) / 1000, MAX_STEP_S);
    lastFrame = now;
    render(now / 1000, dt);
  }

  function run() {
    cancelAnimationFrame(frameId);
    if (isStill()) return;
    lastFrame = performance.now();
    frameId = requestAnimationFrame(tick);
  }

  // With "reduce motion" set in the system nothing moves, so there is nothing to pause.
  function syncPauseButton() {
    const label = paused ? "Play winter animation" : "Pause winter animation";
    pauseButton.classList.toggle("is-paused", paused);
    pauseButton.setAttribute("aria-label", label);
    pauseButton.title = label;
    pauseButton.hidden = reducedMotion.matches;
  }

  function togglePause() {
    paused = !paused;
    localStorage.setItem(PAUSE_STORAGE_KEY, paused ? "true" : "false");
    syncPauseButton();
    run();
  }

  function fitCanvas() {
    const bar = header.getBoundingClientRect();
    const ratio = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
    width = bar.width;
    height = bar.height;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    canvas.style.height = `${height}px`;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.lineCap = "round";
    flakes = Array.from({ length: Math.round(width / BAR_PIXELS_PER_FLAKE) }, () => spawnFlake(true));
    stars = createStars();
    landscape = paintLandscape(ratio);
    // Setting the canvas size wiped it; without this a resize would flicker.
    render(isStill() ? 0 : performance.now() / 1000, 0);
  }

  fitCanvas();
  syncPauseButton();
  run();
  new ResizeObserver(fitCanvas).observe(header);
  pauseButton.addEventListener("click", togglePause);
  reducedMotion.addEventListener("change", () => {
    syncPauseButton();
    run();
  });
  document.fonts.ready.then(fitCanvas);
})();
