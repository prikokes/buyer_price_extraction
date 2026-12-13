from src.utils import configure_environment
configure_environment()
import hydra
from src.pipeline.training import run_train


@hydra.main(version_base=None,config_path="src/configs",config_name="train")
def main(cfg):
    run_train(cfg)


if __name__ == "__main__":
    main()
