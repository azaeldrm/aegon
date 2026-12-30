export const METRICS = {
  prefill: { key: "prefillTokS", unit: "tok/s", how: "Longer is faster.", dp: (v) => v >= 100 ? 0 : 1 },
  decode: { key: "decodeTokS", unit: "tok/s", how: "Longer is faster.", dp: () => 1 },
  ram: { key: "peakRamGib", unit: "GiB", how: "Shorter is better.", dp: () => 2 },
};
export const ENGINE = { npu: "NPU", gpu: "GPU", cpu: "llama.cpp" };
export const fmt = (v, m) => { const d = METRICS[m].dp(v); return v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }); };
export const LEGEND = `<div class="lgd"><span class="npu"><i class="sw"></i>NPU</span><span class="gpu"><i class="sw"></i>GPU</span></div>`;

export const rowsOf = (data, metric, engine) => {
  const { key } = METRICS[metric];
  return data.models.map((model) => {
    const shown = model.phones.map((p) => p.runs.find((r) => r.engine === (engine === "auto" ? p.auto : engine)));
    const longest = Math.max(...shown.filter(Boolean).map((r) => r[key]));
    const lines = data.phones.map((phone, i) => {
      const { runs, gap } = model.phones[i];
      const marks = runs.map((r) => ({ id: r.engine, b: r[key] / longest, on: r === shown[i], best: metric !== "ram" && r === shown[i] && r[key] === longest, text: fmt(r[key], metric) }));
      return { phone, marks, bar: marks.find((k) => k.on), gap: runs.length ? "Runs on the GPU" : gap };
    });
    return { model, lines };
  });
};

const cell = (line, id) => {
  const mark = line.marks.find((k) => k.id === id);
  return mark ? `<span class="v ${id}${mark.on ? "" : " dim"}"><i class="sw"></i><span class="vh">${ENGINE[id]} </span><span data-v="${mark.text}">${mark.text}</span></span>` : `<span class="v"></span>`;
};
const lineHtml = (line, metric) => {
  const { bar } = line;
  const area = bar
    ? `<div class="track" role="img" aria-label="${line.phone}: ${ENGINE[bar.id]} ${bar.text} ${METRICS[metric].unit}"><div class="fill"><i class="${bar.id}" style="--b:${bar.b}"></i></div>${bar.best ? `<i class="end ${bar.id}" data-b="${bar.b}" style="left:${bar.b * 100}%"></i>` : ""}</div>`
    : `<span class="gap${line.marks.length ? " part" : ""}">${line.gap}</span>`;
  const cells = bar ? cell(line, "npu") + cell(line, "gpu") : line.marks.length ? cell(line, "gpu") : "";
  return `<div class="ln"><span class="pn">${line.phone}</span>${area}${cells}</div>`;
};
const SHOWS = { auto: "Bars show the engine Aegon picks.", npu: "Bars show the NPU.", gpu: "Bars show the GPU." };
export const chartHtml = (data, metric, engine) => `<div class="hd">${LEGEND}<p class="hint">${SHOWS[engine]} ${METRICS[metric].how}</p></div><div class="cols" aria-hidden="true"><div class="ln"><span></span><span></span><span>NPU</span><span>GPU</span></div></div><div class="rows">${rowsOf(data, metric, engine).map((r) => `<div class="row"><div class="nm"><svg class="emb" viewBox="0 0 48 48" aria-hidden="true"><use href="#fam-${r.model.family}"/></svg><div><b>${r.model.name}</b><small>${r.model.need} GB recommended</small></div></div><div class="lines">${r.lines.map((l) => lineHtml(l, metric)).join("")}</div></div>`).join("")}</div>`;
