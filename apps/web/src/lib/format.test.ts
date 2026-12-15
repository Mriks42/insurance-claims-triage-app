import { formatDate, parseDate } from "./format";

describe("dates", () => {
  it("shows a date-only value as the same calendar day in any time zone", () => {
    expect(formatDate("2021-05-17")).toBe("May 17, 2021");
    expect(parseDate("2026-01-01").getDate()).toBe(1);
  });
  it("still reads full timestamps as instants", () => {
    expect(parseDate("2026-12-01T12:00:00Z").toISOString()).toBe("2026-12-01T12:00:00.000Z");
  });
});
