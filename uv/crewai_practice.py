from crewai import Agent, Task, Crew, LLM
from crewai_tools import SerperDevTool
from dotenv import load_dotenv
import os

load_dotenv()

# Call Gemini model
llm = LLM(
    api_key=os.getenv("GOOGLE_API_KEY"),
    model="gemini/gemini-1.5-flash",
)

search_tools = SerperDevTool()

clothagent = Agent(
    role="fashiondesigner",
    goal="Create a new clothing line",
    backstory="You are a fashion designer and you help others choose a dress.",
    llm=llm,
    memory=True,
    verbose=False,
)

taakmanager = Task(
    name="Get to know about user",
    description="Help the user find the best clothing options.",
    tools=[search_tools],
    agent=clothagent,
    expected_output="A set of personalized clothing recommendations for the user."  
)

crew = Crew(
    agents=[clothagent],
    tasks=[taakmanager],
    verbose=False
)

result = crew.kickoff()

print(result)
