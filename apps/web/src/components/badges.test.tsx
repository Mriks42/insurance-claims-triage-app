import { render, screen } from "@testing-library/react";
import { StatusBadge, TierBadge } from "./badges";

describe("TierBadge", () => {
  it.each([
    ["high", "High"],
    ["medium", "Medium"],
    ["low", "Low"],
  ])("shows %s as a sentence-case label", (tier, label) => {
    render(<TierBadge tier={tier} />);
    expect(screen.getByTestId("tier-badge")).toHaveTextContent(label);
  });

  it("handles a claim that isn't scored yet", () => {
    render(<TierBadge tier={null} />);
    expect(screen.getByText("Not scored")).toBeInTheDocument();
  });
});

describe("StatusBadge", () => {
  it("uses plain-English status labels", () => {
    render(<StatusBadge status="referred_to_siu" />);
    expect(screen.getByTestId("status-badge")).toHaveTextContent("Referred to SIU");
  });
});
