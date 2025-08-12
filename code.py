import asyncio, csv
from typing import List, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from browser_use import Agent, Controller
from browser_use.llm import ChatOpenAI  # swap to other providers if you prefer

load_dotenv()

# --- Define structured output the agent must return ---
class Professor(BaseModel):
    name: str
    university: str
    department_or_lab: Optional[str] = None
    research_areas: List[str] = Field(default_factory=list)
    recruiting_status: str  # "Yes" | "No" | "Unknown"
    evidence_url: Optional[str] = None
    evidence_snippet: Optional[str] = None
    email: Optional[str] = None

class Results(BaseModel):
    professors: List[Professor]

controller = Controller(output_model=Results)

async def main():
    task = (
        "Find 15 professors in the USA or Canada who work on precision agriculture, "
        "computer vision for agriculture, UAV/drones in agriculture, or agricultural robotics. "
        "For each, open their lab or university page or a recent post to confirm if they are "
        "recruiting PhD students for 2025/2026. Return only structured JSON that matches the schema."
    )

    llm = ChatOpenAI(model="gpt-4o")  # uses OPENAI_API_KEY from .env
    agent = Agent(
        task=task,
        llm=llm,
        controller=controller,
        use_vision=True,  # vision helps it read pages/screenshots
    )

    history = await agent.run()
    result_json = history.final_result()
    if not result_json:
        print("No structured result returned.")
        return

    parsed: Results = Results.model_validate_json(result_json)
    # Write CSV
    with open("professors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name","university","department_or_lab","research_areas","recruiting_status","evidence_url","email","evidence_snippet"])
        for p in parsed.professors:
            w.writerow([
                p.name, p.university, p.department_or_lab,
                "; ".join(p.research_areas), p.recruiting_status,
                p.evidence_url, p.email, (p.evidence_snippet or "")[:300]
            ])
    print("Saved professors.csv")

if __name__ == "__main__":
    asyncio.run(main())