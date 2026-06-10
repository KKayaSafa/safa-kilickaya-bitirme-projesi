from src.diffusion import build_diffusion_generators
from src.judge import build_llm_judge
from src.question_corrector import build_question_corrector
from src.question_pipeline import QuestionPipeline
from src.vlm_judge import build_vlm_judge


def build_pipeline(config, retriever, generator):
    llm_judge = build_llm_judge(config)
    diffusion_generators = build_diffusion_generators(config)
    vlm_judge = build_vlm_judge(config)
    question_corrector = build_question_corrector(config)

    return QuestionPipeline(
        retriever=retriever,
        generator=generator,
        llm_judge=llm_judge,
        diffusion_generators=diffusion_generators,
        vlm_judge=vlm_judge,
        question_corrector=question_corrector,
        config=config,
    )
