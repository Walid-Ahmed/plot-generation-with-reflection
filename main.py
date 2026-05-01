import  config
import utils
import w_utils

prompt = config.prompt.format(
    instruction=config.instruction,
    out_path_v1=config.out_path_v1
)
print(prompt)

result=w_utils.call_model(config.model,prompt)  # returns a dict
code_v1 = utils.extract_code(result["text"])   # pass the string

print("--------------------------------------------")
print(code_v1)
print("--------------------------------------------")
df = utils.load_coffee_sales("coffee_sales.csv")
utils.run_code(code_v1,df)

# Base64 is a way to represent binary data (like images, PDFs, audio) using only printable text characters.

media_type, b64 = w_utils.encode_image_b64(config.out_path_v1)
image=(media_type, b64 )


prompt_critique = config.critique_prompt.format(
    code_v1=code_v1,
    out_path_v2=config.out_path_v2,
    instruction=config.instruction,

)

print(prompt_critique)

result=w_utils.call_model(config.model,prompt_critique,image)  # returns a dict
print(result["text"])
code_v2 = utils.extract_code(result["text"])   # pass the string
utils.run_code(code_v2,df)


