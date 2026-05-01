import  config
import utils
import w_utils

# --- Phase 1: generate chart from text instruction ---
prompt = config.prompt.format(
    instruction=config.instruction,
    out_path_v1=config.out_path_v1
)
print(prompt)

result=w_utils.call_model(config.generation_model,prompt)
code_v1 = utils.extract_code(result["text"])

print("--------------------------------------------")
print(code_v1)
print("--------------------------------------------")
df = utils.load_coffee_sales("coffee_sales.csv")
utils.run_code(code_v1,df)

# --- Phase 2: encode v1 chart as base64 so it can be sent inline in the API request ---
media_type, b64 = w_utils.encode_image_b64(config.out_path_v1)
image=(media_type, b64 )

prompt_critique = config.critique_prompt.format(
    code_v1=code_v1,
    out_path_v2=config.out_path_v2,
    instruction=config.instruction,
)

print(prompt_critique)

# Pass image so the LLM can visually critique the chart, not just review the source code
result=w_utils.call_model(config.reflection_model,prompt_critique,image)
print(result["text"])
code_v2 = utils.extract_code(result["text"])
utils.run_code(code_v2,df)


