#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>
#include <string>

#define CUDA_CHECK(call)                         \
  do {                                           \
    cudaError_t err = (call);                    \
    if (err != cudaSuccess) {                    \
      std::cerr << cudaGetErrorString(err)       \
                << std::endl;                    \
      std::exit(EXIT_FAILURE);                   \
    }                                            \
  } while (0)

constexpr int EMPTY = 0;
constexpr int PLAYER_X = 1;
constexpr int PLAYER_O = -1;

// Check whether either player has won.
__host__ __device__ int CheckWinner(const int* b) {
  const int lines[8][3] = {
      {0, 1, 2}, {3, 4, 5}, {6, 7, 8},
      {0, 3, 6}, {1, 4, 7}, {2, 5, 8},
      {0, 4, 8}, {2, 4, 6}
  };

  for (int i = 0; i < 8; ++i) {
    int a = lines[i][0];
    int c = lines[i][1];
    int d = lines[i][2];

    if (b[a] != EMPTY &&
        b[a] == b[c] &&
        b[c] == b[d]) {
      return b[a];
    }
  }

  return EMPTY;
}

__device__ bool BoardFull(const int* b) {
  for (int i = 0; i < 9; ++i) {
    if (b[i] == EMPTY) return false;
  }
  return true;
}

// Recursive Minimax strategy.
__device__ __noinline__
int Minimax(int* board, int player, int depth) {
  int winner = CheckWinner(board);

  if (winner == PLAYER_X) return 10 - depth;
  if (winner == PLAYER_O) return depth - 10;
  if (BoardFull(board)) return 0;

  int best = player == PLAYER_X ? -100 : 100;

  for (int i = 0; i < 9; ++i) {
    if (board[i] != EMPTY) continue;

    board[i] = player;

    int score = Minimax(
        board, -player, depth + 1);

    board[i] = EMPTY;

    if (player == PLAYER_X) {
      if (score > best) best = score;
    } else {
      if (score < best) best = score;
    }
  }

  return best;
}

// GPU competitor X: evaluate each move using Minimax.
__global__ void MinimaxKernel(
    const int* board, int* scores) {

  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx >= 9) return;

  if (board[idx] != EMPTY) {
    scores[idx] = -1000;
    return;
  }

  // Each thread maintains its own board.
  int local_board[9];

  for (int i = 0; i < 9; ++i) {
    local_board[i] = board[i];
  }

  local_board[idx] = PLAYER_X;

  scores[idx] = Minimax(
      local_board, PLAYER_O, 0);
}

// GPU competitor O: evaluate immediate opportunities.
__global__ void HeuristicKernel(
    const int* board, int* scores) {

  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx >= 9) return;

  if (board[idx] != EMPTY) {
    scores[idx] = -1000;
    return;
  }

  int local_board[9];

  for (int i = 0; i < 9; ++i) {
    local_board[i] = board[i];
  }

  // First preference: winning move.
  local_board[idx] = PLAYER_O;

  if (CheckWinner(local_board) == PLAYER_O) {
    scores[idx] = 100;
    return;
  }

  // Second preference: block opponent's win.
  local_board[idx] = PLAYER_X;

  if (CheckWinner(local_board) == PLAYER_X) {
    scores[idx] = 90;
    return;
  }

  // Third preference: centre.
  if (idx == 4) {
    scores[idx] = 5;
    return;
  }

  // Fourth preference: corners.
  if (idx == 0 || idx == 2 ||
      idx == 6 || idx == 8) {
    scores[idx] = 3;
    return;
  }

  // Otherwise choose an available edge.
  scores[idx] = 1;
}

int SelectBestMove(const int* board,
                   const int* scores) {
  int best_move = -1;
  int best_score = -10000;

  for (int i = 0; i < 9; ++i) {
    if (board[i] == EMPTY &&
        scores[i] > best_score) {
      best_score = scores[i];
      best_move = i;
    }
  }

  return best_move;
}

int main(int argc, char** argv) {
  if (argc == 2 &&
      std::string(argv[1]) == "--devices") {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    std::cout << count << "\n";
    return 0;
  }

  if (argc != 4) {
    std::cerr
        << "Usage: ./competitor.exe X|O device board\n";
    return 1;
  }

  std::string strategy = argv[1];
  int device = std::atoi(argv[2]);
  std::string encoded_board = argv[3];

  if ((strategy != "X" && strategy != "O") ||
      encoded_board.size() != 9) {
    std::cerr << "Invalid arguments\n";
    return 1;
  }

  int board[9];

  for (int i = 0; i < 9; ++i) {
    char c = encoded_board[i];

    if (c != 'X' && c != 'O' && c != '.') {
      std::cerr << "Invalid board\n";
      return 1;
    }

    board[i] = c == 'X' ? PLAYER_X :
               c == 'O' ? PLAYER_O : EMPTY;
  }

  CUDA_CHECK(cudaSetDevice(device));

  // Increase stack space for recursive Minimax.
  CUDA_CHECK(cudaDeviceSetLimit(
      cudaLimitStackSize, 16384));

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(
      &prop, device));

  int* d_board;
  int* d_scores;

  CUDA_CHECK(cudaMalloc(
      &d_board, 9 * sizeof(int)));

  CUDA_CHECK(cudaMalloc(
      &d_scores, 9 * sizeof(int)));

  CUDA_CHECK(cudaMemcpy(
      d_board, board, 9 * sizeof(int),
      cudaMemcpyHostToDevice));

  cudaEvent_t start, stop;

  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  CUDA_CHECK(cudaEventRecord(start));

  if (strategy == "X") {
    MinimaxKernel<<<1, 32>>>(d_board, d_scores);
  } else {
    HeuristicKernel<<<1, 32>>>(d_board, d_scores);
  }

  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float elapsed_ms = 0;

  CUDA_CHECK(cudaEventElapsedTime(
      &elapsed_ms, start, stop));

  int scores[9];

  CUDA_CHECK(cudaMemcpy(
      scores, d_scores, 9 * sizeof(int),
      cudaMemcpyDeviceToHost));

  int move = SelectBestMove(board, scores);

  std::cout << "Competitor: " << strategy << "\n";
  std::cout << "GPU: " << prop.name << "\n";
  std::cout << "Device index: " << device << "\n";
  std::cout << "Kernel time (ms): "
            << elapsed_ms << "\n";

  std::cout << "Candidate scores: ";

  for (int i = 0; i < 9; ++i) {
    std::cout << scores[i] << " ";
  }

  std::cout << "\n";
  std::cout << "MOVE: " << move << "\n";

  CUDA_CHECK(cudaFree(d_board));
  CUDA_CHECK(cudaFree(d_scores));

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));

  return move >= 0 ? 0 : 1;
}