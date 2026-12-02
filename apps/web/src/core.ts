export const labels = ["Left fist", "Right fist", "Both fists", "Both feet"];
export const motor = [
  "FC3",
  "FCZ",
  "FC4",
  "C3",
  "CZ",
  "C4",
  "CP3",
  "CPZ",
  "CP4",
];
export const defaults = {
  channels: motor,
  low: 8,
  high: 30,
  reject_uv: 350,
  offset: 0.5,
  seconds: 3,
};
export const pct = (v: number) =>
  v == null ? "—" : (v * 100).toFixed(1) + "%";
export async function api(url: string, data?: any) {
  const res = await fetch(
    "/api/" + url,
    data === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        },
  );
  if (!res.ok) {
    const j = await res.json().catch(() => ({}));
    throw Error(
      typeof j.detail === "string"
        ? j.detail
        : "Request failed (" + res.status + ")",
    );
  }
  return res.json();
}
export function download(name: string, value: string, type = "text/plain") {
  const u = URL.createObjectURL(new Blob([value], { type }));
  const a = document.createElement("a");
  a.href = u;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(u), 1000);
}
export function readState(key: string, fallback: any) {
  try {
    return JSON.parse(localStorage.getItem(key) || "null") ?? fallback;
  } catch {
    return fallback;
  }
}
export function store(key: string, value: any) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {}
}
export function compatible(models: any[], m: any) {
  return models.filter((x) => m && x.heldout_sha256 === m.heldout_sha256);
}
