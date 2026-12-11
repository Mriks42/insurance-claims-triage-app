import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ClaimDetail } from "@/lib/types";
import { DecisionDialog } from "./ActionBar";

const claim = { id: 1, claim_number: "CLM-2026-004190", claimant: { name: "Carrie Mccall" } } as unknown as ClaimDetail;

describe("DecisionDialog", () => {
  it("needs a reason, then a confirmation step, before saving", async () => {
    const submit = vi.fn().mockResolvedValue(undefined);
    render(<DecisionDialog claim={claim} outcome="denied_fraud" needsHighRiskConfirm={false} onClose={() => {}} onSubmit={submit} />);
    const next = screen.getByRole("button", { name: "Continue" });
    expect(next).toBeDisabled();
    await userEvent.type(screen.getByLabelText(/Reason/), "Damage doesn't match the account");
    await userEvent.click(next);
    expect(screen.getByText(/Confirm: deny as fraud CLM-2026-004190\?/)).toBeInTheDocument();
    expect(submit).not.toHaveBeenCalled();
    await userEvent.click(screen.getByTestId("confirm-decision"));
    expect(submit).toHaveBeenCalledWith("Damage doesn't match the account", false);
  });

  it("asks for explicit confirmation before approving a High-tier claim", async () => {
    const submit = vi.fn().mockResolvedValue(undefined);
    render(<DecisionDialog claim={claim} outcome="approved" needsHighRiskConfirm onClose={() => {}} onSubmit={submit} />);
    await userEvent.type(screen.getByLabelText(/Reason/), "Photos and estimate check out");
    expect(screen.getByRole("button", { name: "Continue" })).toBeDisabled();
    await userEvent.click(screen.getByRole("checkbox"));
    await userEvent.click(screen.getByRole("button", { name: "Continue" }));
    await userEvent.click(screen.getByTestId("confirm-decision"));
    expect(submit).toHaveBeenCalledWith("Photos and estimate check out", true);
  });
});
