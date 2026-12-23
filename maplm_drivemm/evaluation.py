"""Build independent MAPLM prompts and score the four closed-choice tasks."""
from pathlib import PurePosixPath

from .data import QUESTION_TYPES, VIEWS


def build_prompt(frame, question):
    views = '\n'.join(f'{VIEWS[PurePosixPath(path).name]}: <image>' for path in frame.images)
    choices = '\n'.join(f'- {choice}' for choice in question.options)
    instruction = 'Answer with the number from the choices.' if question.kind == 'LAN' else (
        'Answer with the exact text of one choice. Do not explain.'
    )
    return f'{views}\n\n{question.text}\nChoices:\n{choices}\n{instruction}'


def choice_index(completion, options):
    """MAPLM's public scorer picks the first option found, case-insensitively."""
    text = completion.lower()
    return next((index for index, option in enumerate(options) if option.lower() in text), None)


def evaluate(frames, receipts):
    predictions = []
    correct_by_type = dict.fromkeys(QUESTION_TYPES, 0)
    correct_frames = 0
    count = len(frames) * len(QUESTION_TYPES)
    if set(receipts) != set(range(count)):
        raise ValueError('Prediction receipts do not cover exactly the selected MAPLM questions')
    for frame in frames:
        frame_correct = True
        for question in frame.questions:
            index = len(predictions)
            record = receipts[index]
            sample_id = f'{frame.id}/{question.kind}'
            if record['sample_id'] != sample_id:
                raise ValueError(f'Prediction {index} should belong to {sample_id}')
            predicted = choice_index(record['prediction'], question.options)
            correct = predicted == question.answer
            correct_by_type[question.kind] += correct
            frame_correct &= correct
            predictions.append(dict(
                record, frame_id=frame.id, question_type=question.kind, question=question.text,
                options=question.options, answer_index=question.answer, predicted_index=predicted, correct=correct,
            ))
        correct_frames += frame_correct
    metrics = {kind: 100 * correct / len(frames) for kind, correct in correct_by_type.items()}
    metrics.update(QNS=100 * sum(correct_by_type.values()) / count, FRM=100 * correct_frames / len(frames))
    return predictions, dict(metrics_percent=metrics, frames=len(frames), questions=count,
                             unmatched=sum(row['predicted_index'] is None for row in predictions))
