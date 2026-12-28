/** Split pasted skills on commas (Latin or Arabic), semicolons, bullets, and line breaks. */
export function splitList(value: string): string[] {
  const seen = new Set<string>();
  return value
    .split(/[,;،؛\n•]+/)
    .map((item) => item.trim())
    .filter((item) => {
      const key = item.toLowerCase();
      if (!item || seen.has(key)) return false;
      seen.add(key);
      return true;
    });
}
