local dss = game:GetService("DataStoreService")

local dstore = dss:GetDataStore("NNetwork")

local NNetwork = require(game.ServerScriptService.NNetwork.NNetwork)

local Network: NNetwork.NNetwork

Network = NNetwork.new({2, 12, 1}, "TanH")

local dataset = {}

local samplesPerClass = 50
local turns = 2
local noise = 0.12

local function generatePoint()
	local x = math.random() * 2 - 1
	local y = math.random() * 2 - 1

	local distance = x*x + y*y

	return {
		X = {x, y},
		Y = {distance < 0.25 and 0 or 1}
	}
end -- complex function to test

for i = 1, 500 do
	table.insert(dataset, generatePoint())
end

local loss = Network:Train(dataset, {
	Epochs = 1000,
	LearningRate = 0.001,
	BatchSize = 1,
	StopFactor = 100
})

print("Final loss:", loss)

for i = 1, #dataset do
	local prediction = Network:Predict(dataset[i].X)

	print(
		"Target:", dataset[i].Y[1],
		"Prediction:", prediction[1]
	)
end
