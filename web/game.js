// 游戏常量
const BOARD_SIZE = 10;
const EMPTY = 0;
const BLACK_PIECE = 1;
const WHITE_PIECE = 2;
const OBSTACLE = 3;

// 游戏状态
let board = [];
let isWhiteTurn = false; // 黑方先行
let pieceSelected = false;
let selectedRow = -1;
let selectedCol = -1;
let gameOver = false;
let gameResult = "";
let waitingForObstacle = false;
let movedFromRow = -1;
let movedFromCol = -1;
let movedToRow = -1;
let movedToCol = -1;
let stepCount = 0;

// AI相关
let vsAI = false;
let aiIsWhite = true;
let aiThinking = false;

// DOM元素
let gameBoard;
let turnInfo;
let stepInfo;
let statusInfo;
let aiToggleBtn;
let aiColorBtn;
let resetBtn;

// 初始化函数
function init() {
    // 获取DOM元素
    gameBoard = document.getElementById('game-board');
    turnInfo = document.getElementById('turn-info');
    stepInfo = document.getElementById('step-info');
    statusInfo = document.getElementById('status-info');
    aiToggleBtn = document.getElementById('ai-toggle');
    aiColorBtn = document.getElementById('ai-color');
    resetBtn = document.getElementById('reset-game');
    
    // 添加事件监听器
    aiToggleBtn.addEventListener('click', toggleAIMode);
    aiColorBtn.addEventListener('click', toggleAIColor);
    resetBtn.addEventListener('click', resetGame);
    
    // 初始化游戏
    resetGame();
}

// 初始化棋盘
function initializeBoard() {
    // 清空棋盘
    gameBoard.innerHTML = '';
    board = [];
    
    // 创建10x10的棋盘
    for (let i = 0; i < BOARD_SIZE; i++) {
        let row = [];
        
        for (let j = 0; j < BOARD_SIZE; j++) {
            row.push(EMPTY);
            
            // 创建格子元素
            const cell = document.createElement('div');
            cell.className = 'cell';
            cell.dataset.row = i;
            cell.dataset.col = j;
            cell.addEventListener('click', handleCellClick);
            gameBoard.appendChild(cell);
        }
        board.push(row);
    }
    
    // 放置初始棋子
    board[5][4] = BLACK_PIECE; // 黑棋在e6位置
    board[4][5] = WHITE_PIECE; // 白棋在f5位置
    
    // 更新棋盘显示
    updateBoardDisplay();
}

// 更新棋盘显示
function updateBoardDisplay() {
    const cells = gameBoard.querySelectorAll('.cell');
    
    cells.forEach(cell => {
        // 保留cell类，但移除其他特殊类
        cell.className = 'cell';
        
        // 移除所有子元素
        while (cell.firstChild) {
            cell.removeChild(cell.firstChild);
        }
        
        const row = parseInt(cell.dataset.row);
        const col = parseInt(cell.dataset.col);
        
        // 添加棋子或障碍物
        if (board[row][col] === BLACK_PIECE) {
            const piece = document.createElement('div');
            piece.className = 'piece black';
            cell.appendChild(piece);
        } else if (board[row][col] === WHITE_PIECE) {
            const piece = document.createElement('div');
            piece.className = 'piece white';
            cell.appendChild(piece);
        } else if (board[row][col] === OBSTACLE) {
            const obstacle = document.createElement('div');
            obstacle.className = 'obstacle';
            cell.appendChild(obstacle);
        }
        
        // 高亮选中的棋子
        if (pieceSelected && row === selectedRow && col === selectedCol) {
            cell.classList.add('selected');
        }
    });
    
    // 高亮可移动位置
    if (pieceSelected) {
        highlightMovableCells();
    } 
    // 只在当前回合显示当前玩家的可移动路线，并且不在AI思考时显示
    else if (!waitingForObstacle && !(vsAI && aiThinking)) {
        // 只在人类玩家回合显示可移动路线
        const isHumanTurn = !vsAI || 
                          (vsAI && ((isWhiteTurn && !aiIsWhite) || 
                                   (!isWhiteTurn && aiIsWhite)));
        
        if (isHumanTurn) {
            highlightCurrentPlayerMovableCells();
        }
    }
    
    // 如果等待放置障碍物，高亮显示可放置障碍物的位置
    if (waitingForObstacle) {
        highlightPlaceableCells();
    }
    
    // 更新回合和步数信息
    turnInfo.textContent = `当前回合: ${isWhiteTurn ? '白方' : '黑方'}`;
    stepInfo.textContent = `第 ${stepCount} 步`;
}

// 高亮显示当前选中棋子的可移动位置
function highlightMovableCells() {
    const cells = gameBoard.querySelectorAll('.cell');
    
    cells.forEach(cell => {
        const row = parseInt(cell.dataset.row);
        const col = parseInt(cell.dataset.col);
        
        if (board[row][col] === EMPTY && isValidMove(selectedRow, selectedCol, row, col)) {
            cell.classList.add('movable');
        }
    });
}

// 高亮显示当前玩家的可移动位置
function highlightCurrentPlayerMovableCells() {
    const currentPiece = isWhiteTurn ? WHITE_PIECE : BLACK_PIECE;
    let currentRow = -1;
    let currentCol = -1;
    
    // 找到当前玩家的棋子位置
    for (let i = 0; i < BOARD_SIZE; i++) {
        for (let j = 0; j < BOARD_SIZE; j++) {
            if (board[i][j] === currentPiece) {
                currentRow = i;
                currentCol = j;
                break;
            }
        }
        if (currentRow !== -1) break;
    }
    
    if (currentRow !== -1 && currentCol !== -1) {
        const cells = gameBoard.querySelectorAll('.cell');
        
        cells.forEach(cell => {
            const row = parseInt(cell.dataset.row);
            const col = parseInt(cell.dataset.col);
            
            if (board[row][col] === EMPTY && isValidMove(currentRow, currentCol, row, col)) {
                cell.classList.add('opponent-movable');
            }
        });
    }
}

// 高亮显示可放置障碍物的位置
function highlightPlaceableCells() {
    const cells = gameBoard.querySelectorAll('.cell');
    
    cells.forEach(cell => {
        const row = parseInt(cell.dataset.row);
        const col = parseInt(cell.dataset.col);
        
        if (board[row][col] === EMPTY) {
            cell.classList.add('placeable');
        }
    });
}

// 处理格子点击事件
function handleCellClick(event) {
    if (gameOver || (vsAI && aiThinking)) return;
    
    // 如果是AI的回合，不处理点击
    if (vsAI && ((isWhiteTurn && aiIsWhite) || (!isWhiteTurn && !aiIsWhite))) {
        return;
    }
    
    const row = parseInt(event.currentTarget.dataset.row);
    const col = parseInt(event.currentTarget.dataset.col);
    
    if (waitingForObstacle) {
        // 放置障碍物
        if (board[row][col] === EMPTY) {
            // 放置障碍物
            board[row][col] = OBSTACLE;
            
            // 检查游戏是否结束
            if (checkGameOver()) {
                gameOver = true;
                gameResult = (!isWhiteTurn ? "黑方" : "白方") + "获胜！";
                alert(gameResult);
            }
            
            // 增加步数
            stepCount++;
            
            // 切换回合
            isWhiteTurn = !isWhiteTurn;
            waitingForObstacle = false;
            
            // 更新棋盘显示
            updateBoardDisplay();
            
            // 如果是AI的回合，让AI执行移动
            if (!gameOver && vsAI && ((isWhiteTurn && aiIsWhite) || (!isWhiteTurn && !aiIsWhite))) {
                setTimeout(makeAIMove, 500);
            }
        }
    } else if (!pieceSelected) {
        // 选择棋子
        if (board[row][col] === BLACK_PIECE || board[row][col] === WHITE_PIECE) {
            if ((isWhiteTurn && board[row][col] === WHITE_PIECE) ||
                (!isWhiteTurn && board[row][col] === BLACK_PIECE)) {
                pieceSelected = true;
                selectedRow = row;
                selectedCol = col;
                updateBoardDisplay();
            }
        }
    } else if ((board[row][col] === BLACK_PIECE || board[row][col] === WHITE_PIECE) && 
              ((isWhiteTurn && board[row][col] === WHITE_PIECE) ||
               (!isWhiteTurn && board[row][col] === BLACK_PIECE))) {
        // 如果点击了自己的另一个棋子，则选择该棋子
        pieceSelected = true;
        selectedRow = row;
        selectedCol = col;
        updateBoardDisplay();
    } else if (isValidMove(selectedRow, selectedCol, row, col)) {
        // 移动棋子
        const piece = board[selectedRow][selectedCol];
        board[selectedRow][selectedCol] = EMPTY;
        board[row][col] = piece;
        
        // 提示用户放置障碍物
        pieceSelected = false;
        waitingForObstacle = true;
        movedFromRow = selectedRow;
        movedFromCol = selectedCol;
        movedToRow = row;
        movedToCol = col;
        selectedRow = -1;
        selectedCol = -1;
        updateBoardDisplay();
    } else if (row === selectedRow && col === selectedCol) {
        // 取消选择
        pieceSelected = false;
        selectedRow = -1;
        selectedCol = -1;
        updateBoardDisplay();
    }
}

// 检查移动是否有效
function isValidMove(fromRow, fromCol, toRow, toCol) {
    // 检查目标位置是否为空
    if (board[toRow][toCol] !== EMPTY) {
        return false;
    }
    
    // 检查是否可以通过直线移动到达目标位置
    if (canReachByDirectMove(fromRow, fromCol, toRow, toCol)) {
        return true;
    }
    
    // 检查是否可以通过多次直线移动到达目标位置
    return canReachByMultipleDirectMoves(fromRow, fromCol, toRow, toCol);
}

// 检查是否可以通过单次直线移动到达目标位置
function canReachByDirectMove(fromRow, fromCol, toRow, toCol) {
    // 检查是否是直线移动（横、竖）
    const isHorizontal = fromRow === toRow;
    const isVertical = fromCol === toCol;
    
    if (!isHorizontal && !isVertical) {
        return false;
    }
    
    // 检查路径上是否有障碍物或棋子
    let rowStep = 0;
    let colStep = 0;
    
    if (fromRow < toRow) rowStep = 1;
    else if (fromRow > toRow) rowStep = -1;
    
    if (fromCol < toCol) colStep = 1;
    else if (fromCol > toCol) colStep = -1;
    
    let row = fromRow + rowStep;
    let col = fromCol + colStep;
    
    // 检查路径上的每个点是否有障碍物或棋子，以及是否会照面
    while (row !== toRow || col !== toCol) {
        // 检查是否有障碍物或棋子
        if (board[row][col] !== EMPTY) {
            return false;
        }
        
        // 检查路径上的每个点是否会照面
        if (checkFacing(row, col)) {
            return false;
        }
        
        row += rowStep;
        col += colStep;
    }
    
    // 检查终点是否会照面
    if (checkFacing(toRow, toCol)) {
        return false;
    }
    
    return true;
}

// 检查是否可以通过多次直线移动到达目标位置
function canReachByMultipleDirectMoves(fromRow, fromCol, toRow, toCol) {
    // 创建一个标记数组，记录已经访问过的位置
    const visited = Array(BOARD_SIZE).fill().map(() => Array(BOARD_SIZE).fill(false));
    
    // 使用深度优先搜索找到可能的路径
    return dfs(fromRow, fromCol, toRow, toCol, visited);
}

// 深度优先搜索
function dfs(currentRow, currentCol, targetRow, targetCol, visited) {
    // 如果已经到达目标位置，返回true
    if (currentRow === targetRow && currentCol === targetCol) {
        return true;
    }
    
    // 标记当前位置为已访问
    visited[currentRow][currentCol] = true;
    
    // 尝试四个方向的移动（上、下、左、右）
    const directions = [[-1, 0], [1, 0], [0, -1], [0, 1]];
    
    for (const [rowDir, colDir] of directions) {
        let newRow = currentRow;
        let newCol = currentCol;
        
        // 沿着当前方向移动，直到遇到障碍物、棋子、照面或边界
        while (true) {
            newRow += rowDir;
            newCol += colDir;
            
            // 检查是否超出边界
            if (newRow < 0 || newRow >= BOARD_SIZE || newCol < 0 || newCol >= BOARD_SIZE) {
                break;
            }
            
            // 检查是否有障碍物或棋子
            if (board[newRow][newCol] !== EMPTY) {
                break;
            }
            
            // 检查是否会照面
            if (checkFacing(newRow, newCol)) {
                break;
            }
            
            // 如果这个位置已经访问过，跳过
            if (visited[newRow][newCol]) {
                continue;
            }
            
            // 递归搜索
            if (dfs(newRow, newCol, targetRow, targetCol, visited)) {
                return true;
            }
        }
    }
    
    return false;
}

// 检查是否与对方棋子照面
function checkFacing(row, col) {
    // 检查是否与对方棋子照面（在同一横竖直线上且中间无障碍物）
    const currentPiece = isWhiteTurn ? WHITE_PIECE : BLACK_PIECE;
    const opponentPiece = isWhiteTurn ? BLACK_PIECE : WHITE_PIECE;
    
    // 找到对方棋子的位置
    let opponentRow = -1;
    let opponentCol = -1;
    
    for (let i = 0; i < BOARD_SIZE; i++) {
        for (let j = 0; j < BOARD_SIZE; j++) {
            if (board[i][j] === opponentPiece) {
                opponentRow = i;
                opponentCol = j;
                break;
            }
        }
        if (opponentRow !== -1) break;
    }
    
    // 检查是否在同一横竖直线上（斜线不算照面）
    const isHorizontal = row === opponentRow;
    const isVertical = col === opponentCol;
    
    if (!isHorizontal && !isVertical) {
        return false; // 不在同一横竖直线上，不会照面
    }
    
    // 检查中间是否有障碍物
    let rowStep = 0;
    let colStep = 0;
    
    if (row < opponentRow) rowStep = 1;
    else if (row > opponentRow) rowStep = -1;
    
    if (col < opponentCol) colStep = 1;
    else if (col > opponentCol) colStep = -1;
    
    let r = row + rowStep;
    let c = col + colStep;
    
    while (r !== opponentRow || c !== opponentCol) {
        if (board[r][c] === OBSTACLE) {
            return false; // 中间有障碍物，不会照面
        }
        r += rowStep;
        c += colStep;
    }
    
    return true; // 在同一直线上且中间无障碍物，会照面
}

// 检查游戏是否结束
function checkGameOver() {
    // 检查当前玩家是否无法移动
    const nextPiece = isWhiteTurn ? BLACK_PIECE : WHITE_PIECE;
    let nextRow = -1;
    let nextCol = -1;
    
    // 找到下一个玩家的棋子位置
    for (let i = 0; i < BOARD_SIZE; i++) {
        for (let j = 0; j < BOARD_SIZE; j++) {
            if (board[i][j] === nextPiece) {
                nextRow = i;
                nextCol = j;
                break;
            }
        }
        if (nextRow !== -1) break;
    }
    
    // 检查是否有可行的移动
    for (let i = 0; i < BOARD_SIZE; i++) {
        for (let j = 0; j < BOARD_SIZE; j++) {
            if (board[i][j] === EMPTY) {
                // 临时切换回合以检查移动是否有效
                isWhiteTurn = !isWhiteTurn;
                const canMove = isValidMove(nextRow, nextCol, i, j);
                isWhiteTurn = !isWhiteTurn;
                
                if (canMove) {
                    return false; // 有可行的移动，游戏未结束
                }
            }
        }
    }
    
    return true; // 无可行的移动，游戏结束
}

// 切换AI对战模式
function toggleAIMode() {
    vsAI = !vsAI;
    
    if (vsAI) {
        // 默认AI执白方
        aiIsWhite = true;
        statusInfo.textContent = `游戏模式: AI对战 (AI执白方)`;
    } else {
        statusInfo.textContent = `游戏模式: 双人对战`;
    }
    
    resetGame();
}

// 切换AI颜色
function toggleAIColor() {
    if (vsAI) {
        aiIsWhite = !aiIsWhite;
        const aiColor = aiIsWhite ? "白方" : "黑方";
        statusInfo.textContent = `游戏模式: AI对战 (AI执${aiColor})`;
        resetGame();
    }
}

// 重置游戏
function resetGame() {
    // 重置游戏状态
    isWhiteTurn = false; // 黑方先行
    pieceSelected = false;
    selectedRow = -1;
    selectedCol = -1;
    gameOver = false;
    gameResult = "";
    stepCount = 0;
    waitingForObstacle = false;
    movedFromRow = -1;
    movedFromCol = -1;
    movedToRow = -1;
    movedToCol = -1;
    aiThinking = false;
    
    // 初始化棋盘
    initializeBoard();
    
    // 更新UI
    turnInfo.textContent = `当前回合: ${isWhiteTurn ? '白方' : '黑方'}`;
    stepInfo.textContent = `第 ${stepCount} 步`;
    
    // 如果是AI对战且AI执黑方，则让AI先行
    if (vsAI && !aiIsWhite) {
        setTimeout(makeAIMove, 500);
    }
}

// AI移动
function makeAIMove() {
    if (!vsAI || gameOver || aiThinking) {
        return;
    }
    
    aiThinking = true;
    statusInfo.textContent = `游戏模式: AI对战 (AI思考中...)`;
    
    // 模拟AI思考时间
    setTimeout(() => {
        // 简单AI实现：随机选择一个有效移动
        const currentPiece = isWhiteTurn ? WHITE_PIECE : BLACK_PIECE;
        let currentRow = -1;
        let currentCol = -1;
        
        // 找到当前AI的棋子位置
        for (let i = 0; i < BOARD_SIZE; i++) {
            for (let j = 0; j < BOARD_SIZE; j++) {
                if (board[i][j] === currentPiece) {
                    currentRow = i;
                    currentCol = j;
                    break;
                }
            }
            if (currentRow !== -1) break;
        }
        
        // 收集所有可能的移动
        const possibleMoves = [];
        for (let i = 0; i < BOARD_SIZE; i++) {
            for (let j = 0; j < BOARD_SIZE; j++) {
                if (board[i][j] === EMPTY && isValidMove(currentRow, currentCol, i, j)) {
                    possibleMoves.push({toRow: i, toCol: j});
                }
            }
        }
        
        if (possibleMoves.length > 0) {
            // 随机选择一个移动
            const randomMove = possibleMoves[Math.floor(Math.random() * possibleMoves.length)];
            
            // 移动棋子
            board[currentRow][currentCol] = EMPTY;
            board[randomMove.toRow][randomMove.toCol] = currentPiece;
            
            // 收集所有可能的障碍物位置
            const possibleObstacles = [];
            for (let i = 0; i < BOARD_SIZE; i++) {
                for (let j = 0; j < BOARD_SIZE; j++) {
                    if (board[i][j] === EMPTY) {
                        possibleObstacles.push({row: i, col: j});
                    }
                }
            }
            
            if (possibleObstacles.length > 0) {
                // 随机选择一个障碍物位置
                const randomObstacle = possibleObstacles[Math.floor(Math.random() * possibleObstacles.length)];
                
                // 放置障碍物
                board[randomObstacle.row][randomObstacle.col] = OBSTACLE;
                
                // 增加步数
                stepCount++;
                
                // 检查游戏是否结束
                if (checkGameOver()) {
                    gameOver = true;
                    gameResult = (!isWhiteTurn ? "黑方" : "白方") + "获胜！";
                    alert(gameResult);
                }
                
                // 切换回合
                isWhiteTurn = !isWhiteTurn;
            }
        }
        
        // 更新UI
        aiThinking = false;
        statusInfo.textContent = `游戏模式: AI对战 (AI执${aiIsWhite ? '白方' : '黑方'})`;
        updateBoardDisplay();
    }, 1000); // 模拟AI思考1秒
}

// 页面加载完成后初始化游戏
window.addEventListener('DOMContentLoaded', init);