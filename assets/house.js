// The house picture. Window light follows the prediction, the sky follows the clock.
(function () {
  const SKY = [ // hour, sky color, how dark the ground is
    [0, [22, 35, 66], 0.62], [5, [31, 47, 84], 0.55], [7, [214, 160, 140], 0.2], [8.5, [171, 208, 236], 0],
    [17, [168, 205, 236], 0], [18, [206, 208, 214], 0.06], [19, [236, 172, 132], 0.2], [19.8, [196, 128, 124], 0.32], [21, [42, 55, 98], 0.5], [24, [22, 35, 66], 0.62],
  ];

  function mix(hour) {
    let i = 1;
    while (SKY[i][0] < hour) i++;
    const [h0, c0, d0] = SKY[i - 1], [h1, c1, d1] = SKY[i];
    const t = (hour - h0) / (h1 - h0);
    return { sky: `rgb(${c0.map((v, k) => Math.round(v + t * (c1[k] - v))).join(",")})`, dark: d0 + t * (d1 - d0) };
  }

  const WINDOWS = [[150, 128, 34, 30], [200, 128, 34, 30], [150, 178, 34, 34], [262, 162, 44, 38]];

  function svg(side) {
    const panes = WINDOWS.map(([x, y, w, h]) => `
      <rect class="halo" x="${x - 12}" y="${y - 12}" width="${w + 24}" height="${h + 24}" rx="16" filter="url(#soft-${side})"/>
      <rect class="glass" x="${x}" y="${y}" width="${w}" height="${h}" rx="2"/>
      <rect class="light" x="${x}" y="${y}" width="${w}" height="${h}" rx="2"/>
      <path class="bars" d="M${x + w / 2} ${y}v${h}M${x} ${y + h / 2}h${w}"/>`).join("");
    const stars = [[40, 30], [90, 58], [128, 22], [210, 34], [262, 18], [318, 52], [362, 26], [384, 74], [24, 84]]
      .map(([x, y], i) => `<circle cx="${x}" cy="${y + 52}" r="${1 + (i % 2) * 0.6}"/>`).join("");
    return `<svg viewBox="-40 60 480 190" preserveAspectRatio="xMidYMax slice" aria-hidden="true" focusable="false">
      <defs><filter id="soft-${side}" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="9"/></filter></defs>
      <rect class="sky" x="-40" width="480" height="250"/>
      <g class="stars">${stars}</g>
      <circle class="sun" r="17"/><circle class="moon" r="12"/>
      <path class="hill-far" d="M-40 204 Q80 150 190 188 T440 168 V250 H-40Z"/>
      <path class="hill" d="M-40 218 Q110 192 220 208 T440 202 V250 H-40Z"/>
      <g class="tree"><rect x="76" y="176" width="8" height="46" rx="2"/><g class="crown">
        <ellipse cx="80" cy="158" rx="28" ry="34"/><ellipse cx="66" cy="170" rx="18" ry="20"/><ellipse cx="96" cy="172" rx="17" ry="19"/></g></g>
      <path class="wall" d="M132 118 H246 V224 H132Z"/><path class="wall side" d="M246 148 H326 V224 H246Z"/>
      <path class="roof" d="M120 122 L189 76 L258 122Z"/><path class="roof" d="M240 152 L252 132 H322 L336 152Z"/>
      <rect class="door" x="200" y="180" width="28" height="44" rx="2"/><circle class="knob" cx="222" cy="204" r="1.8"/>
      <rect class="night" x="-40" width="480" height="250"/>
      ${panes}
    </svg>`;
  }

  window.energyHouse = {
    // glow: 0 to 1 on the same scale for both houses. wind: m/s, or null when the model has no wind.
    paint(side, hour, glow, wind) {
      const art = document.getElementById(`house-${side}-art`);
      if (!art) return;
      if (!art.firstChild) art.innerHTML = svg(side);
      const { sky, dark } = mix(hour);
      const strength = Math.pow(Math.max(0, Math.min(1, glow)), 0.7);
      art.dataset.glow = strength.toFixed(4);
      art.style.setProperty("--sky", sky);
      art.style.setProperty("--dark", dark.toFixed(3));
      art.style.setProperty("--stars", Math.max(0, (dark - 0.3) * 3).toFixed(3));
      art.style.setProperty("--glow", strength.toFixed(3));
      art.style.setProperty("--sway", `${Math.min(7, wind == null ? 0 : 0.6 * wind).toFixed(2)}deg`);
      const day = (hour - 6) / 14, night = (((hour + 4) % 24)) / 10; // sun 6:00 to 20:00, moon 20:00 to 6:00
      const place = (name, t) => {
        const node = art.querySelector(name), up = t >= 0 && t <= 1;
        node.setAttribute("cx", 20 + 360 * t);
        node.setAttribute("cy", 180 - 92 * Math.sin(Math.PI * t));
        node.style.opacity = up ? 1 : 0;
      };
      place(".sun", day);
      place(".moon", night);
    },
  };
})();
