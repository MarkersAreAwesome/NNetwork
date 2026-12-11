--!strict

local HTTPSerivce = game.HttpService

local TrainingActor = script.Parent.TrainerActor

local Curves = require(script.Parent.Curves) :: {[string]: {Activation: (number) -> number, Derivative: (number) -> number}}

export type NNetwork = {
	Layers: {number},
	W: {[number]: {number}},
	B: {[number]: {number}},
	Activation: string,
	Predict: (self: NNetwork, X: {number}) -> {number},
	Train: (self: NNetwork, Dataset: {{[string]: {number}}}, Options: TrainingOptions) -> TrainingResult,
	Serialize: (self: NNetwork) -> string
}

export type NNetworkClass = {
	new: (LayerSizes: {number}, Activation: string) -> NNetwork,
	fromString: (serial: string) -> NNetwork,
	__index: NNetworkClass,
	Predict: (self: NNetwork, X: {number}) -> {number},
	Train: (self: NNetwork, Dataset: {{[string]: {number}}}, Options: TrainingOptions) -> TrainingResult,
	Serialize: (self: NNetwork) -> string
}

export type TrainingResult = {
	TotalEpochs: number,
	FinalLoss: number,
	BestLoss: number
}

export type TrainingOptions = {
	Epochs: number,
	LearningRate: number,
	BatchSize: number,
	StopFactor: number
}

export type Matrix = {number}

local function XavierInit(FanIn: number, FanOut: number): number
	return math.sqrt(2/(FanIn + FanOut))
end

local function BoxMuller(U1: number, U2: number): (number, number)
	if U1 == 0 then
		U1 = 1.0e-7
	end
	return math.sqrt(-2 * math.log(U1))*math.cos(2*math.pi*U2), math.sqrt(-2 * math.log(U1))*math.sin(2*math.pi*U2)
end

local function RandomSD(Mean: number, SD: number): number
	local a = BoxMuller(math.random(), math.random())
	return Mean + SD*a
end

local NNetwork = {} :: NNetworkClass
NNetwork.__index = NNetwork

function NNetwork.new(LayerSizes: {number}, Activation: string): NNetwork
	local self = setmetatable({}, NNetwork) :: NNetwork
	self.Layers = table.clone(LayerSizes)
	local ActivationFunctions = Curves[Activation]
	assert(ActivationFunctions, "Activation function not found")
	self.Activation = Activation

	self.W = {} :: {[number]: Matrix}

	for n, v in LayerSizes do
		if n == #LayerSizes then continue end
		local SD = XavierInit(LayerSizes[n], LayerSizes[n + 1])
		local result = {}
		self.W[n] = result 
		for _ = 1, v * LayerSizes[n + 1] do
			table.insert(result, RandomSD(0, SD))
		end
	end

	self.B = {} :: {[number]: Matrix}
	for n, v in LayerSizes do
		if n == #LayerSizes then continue end
		local result = {}
		self.B[n] = result
		for _ = 1, LayerSizes[n + 1] do
			table.insert(result, 0)
		end
	end

	return self
end

function NNetwork.fromString(serial: string): NNetwork
	local self = setmetatable({}, NNetwork) :: NNetwork
	local DesData = HTTPSerivce:JSONDecode(serial)
	self.Layers = DesData.Layers
	self.Activation = DesData.Activation
	self.W = DesData.W
	self.B = DesData.B
	return self
end

function NNetwork:Predict(X: {number}): {number}
	local BindableEvent = Instance.new("BindableEvent")
	local Connection: RBXScriptConnection
	local Output: {number}
	Connection = BindableEvent.Event:Connect(function(result: {number})
		Output = result
		assert(typeof(Connection) == "RBXScriptConnection", "Connection is not a RBXScriptConnection")
		Connection:Disconnect()
	end)
	
	TrainingActor:SendMessage("Predict", X, self.W, self.B, self.Layers, self.Activation, BindableEvent)
	
	repeat task.wait() until Output
	return Output
end

function NNetwork:Train(Dataset: {{[string]: {number}}}, Options: TrainingOptions): TrainingResult
	local BindableEvent = Instance.new("BindableEvent")
	if Options.BatchSize ~= 1 then
		warn("Sorry, but no") -- current implementation just doesnt support BS rn
		Options.BatchSize = 1
	end
	
	local Connection: RBXScriptConnection
	local Output: TrainingResult
	
	Connection = BindableEvent.Event:Connect(function(W: {[number]: Matrix}, B: {[number]: Matrix}, result: TrainingResult)
		self.W = W
		self.B = B
		Output = result
		assert(typeof(Connection) == "RBXScriptConnection", "Connection is not a RBXScriptConnection")
		Connection:Disconnect()
	end)
	TrainingActor:SendMessage("Train", self.W, self.B, self.Layers, self.Activation, Dataset, Options, BindableEvent)
	
	repeat task.wait() until Output
	return Output
end

function NNetwork:Serialize(): string
	local result = {} :: {[string]: any}
	
	result.W = self.W
	result.B = self.B
	result.Activation = self.Activation
	result.Layers = self.Layers
	
	return HTTPSerivce:JSONEncode(result)
end

return NNetwork
