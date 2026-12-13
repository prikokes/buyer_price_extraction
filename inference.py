from src.utils import configure_environment
configure_environment()
import hydra
from src.pipeline.inference import run_inference


@hydra.main(version_base=None,config_path="src/configs",config_name="inference")
def main(cfg):
    run_inference(cfg)


if __name__ == "__main__":
    main()
