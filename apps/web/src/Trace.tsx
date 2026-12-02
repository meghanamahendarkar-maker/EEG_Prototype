import React, { useEffect, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
export default function Trace({
  data,
  channels,
  raw,
  filtered,
  start,
  rate,
}: {
  data: any;
  channels: string[];
  raw: boolean;
  filtered: boolean;
  start: number;
  rate: number;
}) {
  const amplitude = useRef<HTMLOutputElement>(null);
  const host = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!host.current || !data?.raw?.length) return;
    const root = host.current;
    const draw = () => {
      root.innerHTML = "";
      const count = data.raw[0].length;
      const time = Array.from({ length: count }, (_, i) => start + i / rate);
      const series: any[] = [{}],
        vals: any[] = [time];
      channels.forEach((c, i) => {
        for (const [enabled, key, col] of [
          [raw, "raw", "#9c7257"],
          [filtered, "filtered", "#217b70"],
        ] as const) {
          if (enabled) {
            series.push({
              label: c + " " + key,
              stroke: col,
              width: 1,
              value: (_: any, v: number) =>
                v == null ? "—" : (v - i * 100).toFixed(1) + " µV",
            });
            vals.push(data[key][i].map((x: number) => x + i * 100));
          }
        }
      });
      return new uPlot(
        {
          width: Math.max(200, root.clientWidth),
          height: Math.max(180, channels.length * 58),
          scales: { x: { time: false } },
          legend: { show: false },
          hooks: {
            setCursor: [
              (plot) => {
                if (!amplitude.current) return;
                const idx = plot.cursor.idx;
                if (idx == null) {
                  amplitude.current.textContent = "";
                  return;
                }
                const y = plot.posToVal(plot.cursor.top || 0, "y");
                const ch = Math.max(
                  0,
                  Math.min(channels.length - 1, Math.round(y / 100)),
                );
                const values = [raw && "raw", filtered && "filtered"]
                  .filter(Boolean)
                  .map(
                    (k) =>
                      String(k) +
                      " " +
                      data[String(k)][ch][idx].toFixed(1) +
                      " µV",
                  );
                amplitude.current.textContent =
                  channels[ch] +
                  " · " +
                  time[idx].toFixed(3) +
                  " s · " +
                  values.join(" / ");
              },
            ],
          },
          series,
          axes: [
            {
              size: 28,
              stroke: "#637873",
              grid: { stroke: "#dee8e4" },
              values: (_, v) => v.map((t) => t.toFixed(1) + "s"),
            },
            {
              size: 45,
              stroke: "#637873",
              grid: { stroke: "#dee8e4" },
              splits: () => channels.map((_, i) => i * 100),
              values: (_, v) => v.map((a) => channels[a / 100] || ""),
            },
          ],
          cursor: { drag: { x: true, y: false } },
        },
        vals as any,
        root,
      );
    };
    let plot = draw();
    const ro = new ResizeObserver(() =>
      plot.setSize({
        width: Math.max(200, root.clientWidth),
        height: Math.max(180, channels.length * 58),
      }),
    );
    ro.observe(root);
    return () => {
      ro.disconnect();
      plot.destroy();
    };
  }, [data, raw, filtered]);
  return (
    <div>
      <div ref={host} />
      <output ref={amplitude} className="readout" />
      <small>
        Time (s) · amplitude in µV · channels offset by 100 µV · drag to zoom,
        double-click to reset
      </small>
    </div>
  );
}
