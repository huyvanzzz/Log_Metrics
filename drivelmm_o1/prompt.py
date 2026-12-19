"""Query construction (identical to InternVLChatModel.chat) and the token spans the attention export needs."""
from .data import PROMPT_PREFIX
from .remote.conversation import get_conv_template

IMG_START, IMG_END, IMG_CONTEXT = '<img>', '</img>', '<IMG_CONTEXT>'
IMG_START_ID, IMG_END_ID, IMG_CONTEXT_ID = 92544, 92545, 92546
NUM_VIEWS, TOKENS_PER_VIEW = 6, 256
NUM_IMAGE_TOKENS = NUM_VIEWS * TOKENS_PER_VIEW
TEMPLATE = 'internvl2_5'


def build_question(sample):
    """MVPruner: prompt + '\\n<image>\\n' + question."""
    return PROMPT_PREFIX + '\n<image>\n' + sample['question']


def build_query(question, template_name=TEMPLATE, num_patches=NUM_VIEWS, num_image_token=TOKENS_PER_VIEW):
    """Chat-template prompt with the single `<image>` placeholder expanded (what `model.chat` feeds the tokenizer).
    Returns (query, eos_token_text)."""
    template = get_conv_template(template_name)
    template.append_message(template.roles[0], question)
    template.append_message(template.roles[1], None)
    query = template.get_prompt()
    query = query.replace('<image>', IMG_START + IMG_CONTEXT * (num_image_token * num_patches) + IMG_END, 1)
    return query, template.sep.strip()


def spans(input_ids, img_context_id=IMG_CONTEXT_ID, img_end_id=IMG_END_ID, expected_image_tokens=NUM_IMAGE_TOKENS):
    """For one unpadded 1-D id list: positions of the image tokens and the first position after `</img>`.

    The mean-query span is [text_start, len(ids)) = everything after `</img>`:
    `\\n` + question + `<|im_end|>` + `\\n` + `<|im_start|>assistant` + `\\n`."""
    ids = [int(i) for i in input_ids]
    image = [i for i, token in enumerate(ids) if token == img_context_id]
    ends = [i for i, token in enumerate(ids) if token == img_end_id]
    if len(image) != expected_image_tokens:
        raise ValueError(f'expected {expected_image_tokens} image tokens, found {len(image)}')
    if len(ends) != 1 or image[-1] + 1 != ends[0] or image[-1] - image[0] + 1 != len(image):
        raise ValueError('image tokens are not one contiguous block closed by a single </img>')
    return dict(image_start=image[0], image_end=image[-1] + 1, text_start=ends[0] + 1, length=len(ids))
