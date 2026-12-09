// The three steps: which one is open, Play, and painting the charts at the chosen time.
(function () {
  const dash = (window.dash_clientside = window.dash_clientside || {});
  const DAY = 144, AHEAD = 8; // readings per day; free space to the right of the newest one
  const none = () => window.dash_clientside.no_update;
  const skip = (n) => Array(n).fill(none());
  const triggered = () => ((window.dash_clientside.callback_context || {}).triggered_id);
  const wh = (v) => `${Math.round(v)} Wh`;
  const stamp = (text) => new Date(text); // local clock, only used for showing hours and days
  const clock = (text) => text.slice(11, 16);
  const hourOf = (text) => Number(text.slice(11, 13)) + Number(text.slice(14, 16)) / 60;
  const dayName = (text) => stamp(text).toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short" });
  const el = (type, children, className) => ({ namespace: "dash_html_components", type, props: { children, className } });
  const reading = (base, name, step) => base.lines[name][step];

  function chart(source, changes) {
    return { ...source, ...changes, layout: { ...source.layout, ...(changes.layout || {}) } };
  }
  function cut(trace, from, to) {
    return { ...trace, x: trace.x.slice(from, to), y: trace.y.slice(from, to) };
  }
  function niceTop(values) { // in steps, so the scale does not jitter while playing
    const top = Math.max(...values) * 1.06;
    return [150, 300, 450, 600, 800, 1000, 1200].find((v) => v >= top) || top;
  }
  function verticalLine(x) {
    return [{ type: "line", x0: x, x1: x, y0: 0, y1: 1, yref: "paper", line: { color: "#f8fafc", width: 1.5, dash: "dot" } }];
  }

  dash.story = {
    go(_1, _2, _3, _back, _next, active) {
      const id = triggered();
      const target = id === "back" ? active - 1 : id === "next" ? active + 1 : Number(String(id).slice(3));
      const open = Math.min(3, Math.max(1, target || active));
      if (open !== active) window.scrollTo({ top: 0 });
      return open;
    },

    show(active) {
      const on = [1, 2, 3].map((i) => i === active);
      on.forEach((yes, i) => {
        const button = document.getElementById(`go-${i + 1}`);
        if (button) yes ? button.setAttribute("aria-current", "step") : button.removeAttribute("aria-current");
      });
      return [...on.map((yes) => (yes ? "step" : "step hidden")), ...on.map((yes) => (yes ? "on" : "")),
        active === 3 ? "time-bar hidden" : "time-bar", active === 1, active === 3];
    },

    // Play and Pause. Opening step 3 or another week also stops it.
    play(_clicks, active, _week, stopped, step) {
      const id = triggered();
      if (id === "week" || (id === "active" && active === 3)) return [true, none()];
      if (id !== "play") return skip(2);
      const last = 7 * DAY - 1;
      return [!stopped, stopped && step >= last ? 0 : none()];
    },

    tick(_n, step, speed, stopped) {
      const last = 7 * DAY - 1;
      if (stopped) return skip(2);
      const next = Math.min(last, step + speed);
      return [next >= last, next];
    },

    playLabel: (stopped) => (stopped ? ["Play", "play"] : ["Pause", "play playing"]),

    paintTime(base, step) {
      if (!base) return skip(2);
      const days = base.days.map((d) => el("Span", d));
      const text = base.dates[step];
      return [`${dayName(text)}, ${clock(text)}`, days];
    },

    paintPredict(base, step, active, view) {
      if (!base || active !== 1) return skip(6);
      const last = base.dates.length - 1, hasNext = step < last;
      const from = view === "week" ? 0 : Math.max(0, step + AHEAD - DAY), to = step + 1;
      const [actual, guess, dot] = base.charts.predict.data;
      const shownGuess = cut(guess, from, hasNext ? to + 1 : to);
      const shownActual = cut(actual, from, to);
      const end = view === "week" ? last : Math.min(last, from + DAY);
      const week = view === "week";
      const figure = chart(base.charts.predict, {
        data: [shownActual, shownGuess, { ...dot, x: hasNext ? [base.dates[step + 1]] : [], y: hasNext ? [reading(base, "next", step + 1)] : [] }],
        layout: {
          uirevision: "predict",
          xaxis: { ...base.charts.predict.layout.xaxis, range: [base.dates[from], base.dates[end]], autorange: false,
            tickformat: week ? "%a %d" : "%a %H:%M", dtick: week ? 86400000 : 4 * 3600000 },
          yaxis: { ...base.charts.predict.layout.yaxis, range: [0, niceTop([...shownActual.y, ...shownGuess.y])], autorange: false },
        },
      });
      const p = reading(base, "next", step), a = reading(base, "actual", step);
      return [figure, wh(p), wh(a), wh(Math.abs(p - a)), hasNext ? wh(reading(base, "next", step + 1)) : "Week over",
        hasNext ? `Next guess, ${clock(base.dates[step + 1])}` : "Next guess"];
    },

    paintWhatIf(base, result, step, active) {
      if (!base || !result || base.week !== result.week || active !== 2) return skip(7);
      const source = base.charts.what;
      const figure = chart(source, {
        data: [source.data[0], { ...source.data[1], y: result.after }],
        layout: { uirevision: String(base.week), shapes: verticalLine(base.dates[step]),
          yaxis: { ...source.layout.yaxis, range: [0, result.top] } },
      });
      const before = reading(base, "before", step), after = result.after[step];
      const hour = hourOf(base.dates[step]);
      const wind = (c) => (c.Windspeed ? c.Windspeed[step] : null);
      window.energyHouse.paint("a", hour, before / result.top, wind(base.conditions));
      window.energyHouse.paint("b", hour, after / result.top, wind(result.conditions));
      const facts = (c) => {
        const at = (k, digits, unit) => (c[k] ? `${c[k][step].toFixed(digits)}${unit}` : null);
        return [["Inside", [at("T_in", 1, " °C"), at("RH_in", 0, "% RH")]], ["Outside", [at("T_out", 1, " °C"), at("RH_out", 0, "% RH")]],
          ["Wind", [at("Windspeed", 1, " m/s")]]]
          .map(([name, values]) => [name, values.filter(Boolean).join(", ")]).filter(([, text]) => text)
          .map(([name, text]) => el("Div", [el("Span", `${name} `), text]));
      };
      const signed = (now, was) => { const p = Math.round(100 * (now / was - 1)); return p > 0 ? `+${p}%` : p < 0 ? `${p}%` : "no change"; };
      const average = [el("Span", "Week average: "), el("Strong", `${wh(result.meanBefore)} becomes ${wh(result.meanAfter)}`),
        ` (${signed(result.meanAfter, result.meanBefore)}). Actual usage was ${wh(result.meanActual)}.`];
      return [figure, wh(before), wh(after), signed(after, before), facts(base.conditions), facts(result.conditions), average];
    },

    paintWhy(base, hours, active) {
      if (!base || active !== 3) return skip(4);
      const source = base.charts.compare;
      const figure = chart(source, {
        data: source.data.map((t) => cut(t, 0, hours + 1)),
        layout: { uirevision: "why", shapes: verticalLine(base.dates[hours]) },
      });
      return [figure, ...["actual", "next", "before"].map((k) => wh(reading(base, k, hours)))];
    },
  };

  // Touching the time slider pauses Play, so the two do not fight.
  const pause = (event) => {
    if (event.target.closest && event.target.closest("#time-track")) window.dash_clientside.set_props("tick", { disabled: true });
  };
  document.addEventListener("pointerdown", pause, true);
  document.addEventListener("keydown", pause, true);
})();
