import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { BriefMarkdown, linkCitations } from "./BriefPanel";

const passages = [{ marker: "G1", chunk_id: 42, doc_title: "Fraud Red Flags", section: "1.3 Documentation", text: "..." }];

describe("BriefMarkdown", () => {
  it("renders dollar amounts literally (no maths formatting)", () => {
    render(<BriefMarkdown text="Repair estimate $4,200 against a $1,000 deductible and $500 excess." passages={[]} onOpenPassage={() => {}} />);
    expect(screen.getByTestId("brief-text")).toHaveTextContent("Repair estimate $4,200 against a $1,000 deductible and $500 excess.");
  });

  it("renders markdown structure", () => {
    render(<BriefMarkdown text={"**Summary**: short.\n\n- first point\n- second point"} passages={[]} onOpenPassage={() => {}} />);
    expect(screen.getByText("Summary").tagName).toBe("STRONG");
    expect(screen.getAllByRole("listitem")).toHaveLength(2);
  });

  it("makes citations clickable and opens the passage", async () => {
    const open = vi.fn();
    render(<BriefMarkdown text="No police report [G1]." passages={passages} onOpenPassage={open} />);
    await userEvent.click(screen.getByTestId("citation"));
    expect(open).toHaveBeenCalledWith(42);
  });

  it("leaves unknown markers as plain links, not buttons", () => {
    render(<BriefMarkdown text="See [G7]." passages={passages} onOpenPassage={() => {}} />);
    expect(screen.queryByTestId("citation")).toBeNull();
  });

  it("links adjacent citations separately", () => {
    expect(linkCitations("x [G1][G3].")).toBe("x [G1](#cite-G1)[G3](#cite-G3).");
  });
});
