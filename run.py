"""论文代码统一入口，默认运行可靠性迁移和注意力版本。"""

import sys
from experiments.run_reliability_graph_transfer import main


if __name__ == '__main__':
    if '--mode' not in sys.argv and not any(arg.startswith('--mode=') for arg in sys.argv):
        sys.argv.extend(['--mode', 'reliable'])
    main()
