// Keeps dragging smooth: one request at a time, always with the newest slider values.
// Without this, a fast drag starts many requests at once and they slow each other down.
(function () {
  let busySince = 0, pending = null, shownWeek = null, count = 0;
  const STUCK_MS = 30000; // if an answer never comes, allow requests again

  function send(request) {
    busySince = Date.now();
    request.id = ++count;
    request.full = request.week !== shownWeek; // a new week needs everything again
    shownWeek = request.week;
    return request;
  }

  window.dash_clientside = window.dash_clientside || {};
  window.dash_clientside.energy = {
    queue(week, values, live, settings) {
      const dash = window.dash_clientside;
      const moved = {};
      (dash.callback_context.triggered || []).forEach(({ prop_id }) => {
        const cut = prop_id.lastIndexOf(".");
        if (prop_id[0] === "{") moved[JSON.parse(prop_id.slice(0, cut)).key] = prop_id.slice(cut + 1);
      });
      const onlyDrag = Object.values(moved).length > 0 && Object.values(moved).every((p) => p === "drag_value");
      if (onlyDrag && !settings.live) return dash.no_update;

      const offsets = {};
      settings.keys.forEach((key, i) => {
        const dragging = moved[key] === "drag_value" && live[i] != null;
        offsets[key] = (dragging ? live[i] : values[i]) || 0;
      });
      const request = { week, offsets };
      const waited = busySince ? Date.now() - busySince : 0;
      if (waited >= STUCK_MS) shownWeek = null; // unknown state, so ask for everything
      if (busySince && waited < STUCK_MS) {
        pending = request;
        return dash.no_update;
      }
      return send(request);
    },

    done(id) {
      const dash = window.dash_clientside;
      if (id !== count) return dash.no_update;
      busySince = 0;
      if (pending) {
        const next = pending;
        pending = null;
        dash.set_props("request", { data: send(next) });
      }
      return dash.no_update;
    },
  };
})();
