from langchain_community.tools import (DuckDuckGoSearchRun, ShellTool, tool,
                                       StructuredTool, BaseTool)
from pydantic import BaseModel, Field
from typing import Type


## DuckDuckGo Tool ##
search_tool1 = DuckDuckGoSearchRun()

result1 = search_tool1.invoke("which footballer has leading goals in epl 2026?")
print(f"DuckDuckGoSearch -> {result1}")


## Shell Tool ##
search_tool2 = ShellTool()
result2 = search_tool2.invoke("pwd")
print(f"ShellTool -> {result2}")



## Custom Tool ##

@tool
def multiply(a:int, b:int):
    """Multiply two numbers"""
    return a*b

result3 = multiply.invoke({"a":3, "b":4})
print(f"Custom Tool -> {result3}")
print(f"Custom Tool Name -> {search_tool2.name}")
print(f"Custom Tool Description -> {search_tool2.description}")
print(f"Custom Tool Args -> {search_tool2.args}")



## Structured Tool ##

class MultiplyInput(BaseModel):
    a: int = Field(description="The first number to multiply")
    b: int = Field(description="The second number to multiply")

def multiply_func(a, b):
    return a*b

multiply_tool = StructuredTool.from_function(
    func=multiply_func,
    name="multiply",
    description="Multiply two numbers",
    args_schema=MultiplyInput
)

result4 = multiply_tool.invoke({"a":3, "b":6})

print(f"Multiply Tool -> {result4}")
print(f"Multiply Tool Name -> {multiply_tool.name}")
print(f"Multiply Tool Description -> {multiply_tool.description}")
print(f"Multiply Tool Args -> {multiply_tool.args}")



## Using Base Tool ##
class MultiplyTool(BaseTool):
    name: str = "multiply"
    description: str = "Multiply two numbers"
    args_schema: Type[BaseModel] = MultiplyInput

    def _run(self, a:int, b:int) -> int:
        return a*b

multiply_tool1 = MultiplyTool()
result5 = multiply_tool1.invoke({"a": 7, "b": 8})
print(f"Multiply Tool using BaseTool -> {result5}")

