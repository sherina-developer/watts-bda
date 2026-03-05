async function getJSON(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Request failed");
  return data;
}

function toLocalDatetimeInput(dateText) {
  const d = new Date(dateText);
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function createMetricCard(label, value) {
  const div = document.createElement("div");
  div.className = "metric";
  div.innerHTML = `<h3>${label}</h3><p>${value}</p>`;
  return div;
}

function safe(text) {
  return String(text).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
}

async function init() {
  const meta = await getJSON("/api/meta");
  const zones = meta.zones;

  const metricsDiv = document.getElementById("metrics");
  metricsDiv.appendChild(createMetricCard("MAE", meta.metrics.mae.toFixed(2)));
  metricsDiv.appendChild(createMetricCard("RMSE", meta.metrics.rmse.toFixed(2)));
  metricsDiv.appendChild(createMetricCard("R2", meta.metrics.r2.toFixed(4)));
  metricsDiv.appendChild(createMetricCard("MAPE", `${meta.metrics.mape_pct.toFixed(2)}%`));

  const zoneSelect = document.getElementById("zone");
  const optZoneSelect = document.getElementById("optZone");
  zones.forEach((z) => {
    const opt1 = document.createElement("option");
    opt1.value = z.code;
    opt1.textContent = z.label;
    zoneSelect.appendChild(opt1);

    const opt2 = document.createElement("option");
    opt2.value = z.code;
    opt2.textContent = z.label;
    optZoneSelect.appendChild(opt2);
  });

  document.getElementById("datetime").value = toLocalDatetimeInput(meta.datetime_max);
  document.getElementById("optDate").value = meta.datetime_max.slice(0, 10);

  document.getElementById("predictBtn").addEventListener("click", async () => {
    const result = document.getElementById("predictResult");
    result.textContent = "Predicting...";
    try {
      const data = await getJSON("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          zone: zoneSelect.value,
          datetime: document.getElementById("datetime").value,
        }),
      });
      result.textContent =
        `Zone: ${data.zone_label}\n` +
        `Datetime: ${data.datetime}\n` +
        `Predicted Load: ${data.predicted_load_mw.toFixed(2)} MW\n` +
        `95% Range: ${data.lower_95_mw.toFixed(2)} - ${data.upper_95_mw.toFixed(2)} MW\n` +
        `Range Status: ${data.range_status}\n` +
        `Demand Level: ${data.demand_level}`;
    } catch (err) {
      result.textContent = err.message;
    }
  });

  document.getElementById("optBtn").addEventListener("click", async () => {
    const box = document.getElementById("optResult");
    box.innerHTML = "Optimizing...";
    try {
      const data = await getJSON("/api/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          zone: optZoneSelect.value,
          date: document.getElementById("optDate").value,
        }),
      });
      const rows = data.best_hours
        .map(
          (r) =>
            `<li>${safe(r.datetime)} | ${r.predicted_load_mw.toFixed(2)} MW | ${safe(r.demand_level)} | ` +
            `95% ${r.lower_95_mw.toFixed(2)} - ${r.upper_95_mw.toFixed(2)} MW</li>`
        )
        .join("");
      box.innerHTML = `<strong>${safe(data.zone_label)} - ${safe(data.date)}</strong><ol>${rows}</ol>`;
    } catch (err) {
      box.textContent = err.message;
    }
  });
}

init().catch((err) => {
  document.body.insertAdjacentHTML("beforeend", `<pre class="result">${safe(err.message)}</pre>`);
});
