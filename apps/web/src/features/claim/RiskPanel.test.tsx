import { render, screen } from "@testing-library/react";
import { RiskPanel } from "./RiskPanel";

describe("RiskPanel", () => {
  it("shows tier, percentile and reasons, never a probability", () => {
    render(
      <RiskPanel
        risk={{ tier: "high", percentile: 97, reasons: ["Policyholder was at fault", "No police report filed"], model_version: "v", scored_at: "2026-12-01T00:00:00Z" }}
      />,
    );
    expect(screen.getByTestId("percentile")).toHaveTextContent("Higher risk than 97% of claims");
    expect(screen.getByTestId("reasons").children).toHaveLength(2);
    expect(screen.getByTestId("risk-panel").textContent).not.toMatch(/probability|0\.\d+|score:/i);
  });

  it("explains a claim that is still being scored", () => {
    render(<RiskPanel risk={null} />);
    expect(screen.getByText("This claim is still being scored.")).toBeInTheDocument();
  });
});
